"""HCP loop stage: pair joining reaches the whole first neighbour shell, the cap test sees every plane of its
families, and surviving interstitials that continue a loop's sheet outside its cluster join the contour."""
import math

import numpy as np
import pytest

from savi import interface
from savi.crystal_physics import CrystalPhysics
from savi.habit_plane import hcp_plane_normal, hcp_plane_variants
from savi.venuFeat import pair_join_reach

A, C = 3.2008, 5.2268


def test_pair_reach_is_the_lattice_parameter_in_cubic_structures():
    assert pair_join_reach({'structure': 'bcc', 'lat_param': 3.165}) == 3.165
    assert pair_join_reach({'structure': 'fcc', 'lat_param': 3.61}) == 3.61
    assert pair_join_reach({'lat_param': 2.87}) == 2.87


@pytest.mark.parametrize('a,c', [(A, C), (2.95, 4.68), (3.232, 5.149), (3.2, 3.2 * 1.856)])
def test_hcp_pair_reach_lies_between_the_first_and_second_shells(a, c):
    reach = pair_join_reach({'structure': 'hcp', 'lat_param': a, 'lat_c': c})
    first = (a, math.sqrt(a * a / 3 + c * c / 4))       # in-plane and out-of-plane first neighbours
    second = math.sqrt(4 * a * a / 3 + c * c / 4)
    assert max(first) < reach < second
    assert reach == pytest.approx(0.5 * (max(first) + second))


def test_hcp_pair_reach_without_a_recorded_c_uses_the_ideal_ratio():
    assert pair_join_reach({'structure': 'hcp', 'lat_param': 3.2}) == pytest.approx(
        pair_join_reach({'structure': 'hcp', 'lat_param': 3.2, 'lat_c': 3.2 * math.sqrt(8 / 3)}))


def test_cap_test_planes_hold_every_plane_of_their_families():
    cp = CrystalPhysics('hcp', {'a': A, 'c': C})
    listed = {tuple(v) for v in cp._std_planes_4idx.values()}
    for family in ((0, 0, 0, 1), (1, 0, -1, 0), (1, 0, -1, 1), (1, 1, -2, 2)):
        for variant in hcp_plane_variants(family):
            # a plane and its inverse are one plane
            assert variant in listed or tuple(-x for x in variant) in listed, variant
    for name, hkil in cp._std_planes_4idx.items():
        assert abs(float(np.dot(cp._std_planes_cart[name], hcp_plane_normal(hkil, C / A)))) == pytest.approx(1.0, abs=1e-9)
    # a loop on any plane of a pyramidal family is matched at zero degrees
    for family in ((1, 0, -1, 1), (1, 1, -2, 2)):
        for variant in hcp_plane_variants(family):
            match = cp.match_plane(hcp_plane_normal(variant, C / A), tolerance_deg=15.0)
            assert match['matched'] and match['angle_error'] < 1e-4


def _sheet(extra, labels, sizes=None):
    """A 4 x 4 sheet of surviving interstitials of cluster 1 in the plane z = 50, spacing a, plus extra atoms."""
    coords = [[10 + A * i, 10 + A * j, 50.0, 1, 1, 1] for i in range(4) for j in range(4)]
    for position, label in zip(extra, labels):
        coords.append([*position, 1, label, 1])
    cascade = {'structure': 'hcp', 'lat_param': A, 'lat_c': C, 'coords': coords,
               'cluster_sizes': dict({'1': 16}, **(sizes or {}))}
    return cascade, list(range(16))


def _adopt(cascade, members):
    rows, points = interface._adopt_sheet_survivors(cascade, '1', members, [0, 0, 1.0], [15.0, 15.0, 50.0])
    return rows, points


def test_a_free_atom_in_the_sheet_next_to_the_loop_is_adopted():
    edge = 10 + 3 * A
    cascade, members = _sheet([(edge + 1.8 * A, 12.0, 50.5)], [-1])
    rows, points = _adopt(cascade, members)
    assert rows == [16] and np.allclose(points[0], (edge + 1.8 * A, 12.0, 50.5))


def test_atoms_too_far_or_off_the_sheet_are_left():
    edge = 10 + 3 * A
    cascade, members = _sheet([(edge + 2.3 * A, 12.0, 50.0),          # beyond the reach
                               (edge + 1.0 * A, 12.0, 50.0 + 0.6 * C)],  # above the sheet
                              [-1, -1])
    assert _adopt(cascade, members)[0] == []


def test_adoption_chains_through_adopted_atoms():
    edge = 10 + 3 * A
    cascade, members = _sheet([(edge + 1.8 * A, 12.0, 50.0), (edge + 3.5 * A, 12.0, 50.0), (edge + 7.0 * A, 12.0, 50.0)],
                              [-1, -1, -1])
    assert _adopt(cascade, members)[0] == [16, 17]


def test_only_free_atoms_and_atoms_of_small_clusters_are_candidates():
    edge = 10 + 3 * A
    extra = [(edge + 1.5 * A, 11.0, 50.0), (edge + 1.5 * A, 14.0, 50.0), (edge + 1.5 * A, 17.0, 50.0)]
    extra.append((edge + 1.5 * A, 20.0, 50.0))
    cascade, members = _sheet(extra, [2, 3, 4, 5], sizes={'2': 4, '3': 12, '4': -30, '5': -3})
    # small clusters of either sign (2: net 4, 5: net -3) give up their atoms; the large interstitial cluster 3
    # and the large vacancy cluster 4 keep theirs
    assert _adopt(cascade, members)[0] == [16, 19]


def test_an_atom_adopted_by_another_contour_is_left():
    edge = 10 + 3 * A
    cascade, members = _sheet([(edge + 1.5 * A, 11.0, 50.0), (edge + 1.5 * A, 15.0, 50.0)], [-1, -1])
    rows, _ = interface._adopt_sheet_survivors(cascade, '1', members, [0, 0, 1.0], [15.0, 15.0, 50.0], exclude=[16])
    assert rows == [17]


def test_adoption_uses_the_nearest_periodic_image():
    cascade, members = _sheet([(10 - 1.5 * A + 200.0, 12.0, 50.0)], [-1])
    rows, points = interface._adopt_sheet_survivors(cascade, '1', members, [0, 0, 1.0], [15.0, 15.0, 50.0],
                                                   box=[200.0, 200.0, 200.0])
    assert rows == [16] and points[0][0] == pytest.approx(10 - 1.5 * A)
    assert interface._adopt_sheet_survivors(cascade, '1', members, [0, 0, 1.0], [15.0, 15.0, 50.0])[0] == []


def test_line_survivors_lists_each_surviving_interstitial_once():
    coords = [[0, 0, 0, 0, 1, 0], [1, 0, 0, 1, 1, 0], [2, 0, 0, 1, 1, 1],     # a triad: site, atom, surviving atom
              [5, 0, 0, 0, 1, 0], [6, 0, 0, 1, 1, 0]]                          # a pair: site, atom
    cascade = {'coords': coords, 'clusters': {'1': [0, 1, 2, 3, 4]}}
    lines = [{'mainPoints': [(0, 0), (0, 1), (0, 2)]}, {'points': [3, 4], 'subLine': {'points': [2]}}]
    points, local = interface._line_survivors(lines, cascade, '1')
    assert local == [2] and np.allclose(points, [[2, 0, 0]])


def test_a_decisive_pair_field_names_the_translation_of_a_vacancy_loop():
    """The vacancies of a basal c loop and of a basal c+a loop are the same two layers. The displaced atoms
    around them tell the two apart; in-plane fault shifts and too few pairs do not."""
    from savi.parent_directions import hcp_table, line_reading
    a, c = 3.234, 5.168
    table = hcp_table(a, c)
    rng = np.random.default_rng(3)
    sites = np.c_[rng.uniform(-20, 20, (400, 2)), np.zeros(400)]
    coords = [[*s, 0, 1, 1] for s in sites]
    cascade = dict(coords=coords, clusters={1: list(range(len(coords)))})
    from types import SimpleNamespace
    read_c = dict(eq=SimpleNamespace(t=[0, 0, 1.]), err=(True,), matched_direction='<c>')
    lines = [dict(points=[i], forceAlign=dict(read_c)) for i in range(len(coords))]
    assert {line_reading(ln['forceAlign'], table) for ln in lines} == {'<c>'}
    along = lambda v, n: np.outer(rng.uniform(0.6, 1.4, n) * rng.choice([-1, 1], n), np.asarray(v) / np.linalg.norm(v))
    ca = np.asarray(table.parents['<c+a>_0'], float)
    cases = [(along(ca, 400), '<c+a>_0'),                    # as built: every pair along the translation
             (along([0, 0, 1.], 400), None),                 # a c loop: the lines already say so
             (along([1., 0, 0], 400), None),                 # fault shifts in the basal plane are left out
             (along(ca, 60), None)]                          # too few pairs to decide
    for D, expect in cases:
        pool = (sites[:len(D)], D)
        got = interface._vacancy_pair_parent(lines, table, cascade, 1, pool, 2 * a)
        assert (got or {}).get('label') == expect


class _Table:
    parents = {'<c>': np.array([0.0, 0.0, C])}
    burgers_type = {'<c>': '<0001>'}
    indices = {'<c>': (0, 0, 0, 1)}

    def unit(self, name):
        return np.array([0.0, 0.0, 1.0])


def _dissociated_case(monkeypatch, population, mode=None, basis=None):
    """Two half-step pieces of one cluster and a stand-in outline of radius 15 A on the plane normal to c."""
    from types import SimpleNamespace
    t = np.linspace(0, 2*np.pi, 73)
    ring = np.c_[15*np.cos(t), 15*np.sin(t), 0*t] + 50.0

    def emit(cid, cascade, hulls, loops, lines, rec, lab, b_unit, table, *rest):
        assert np.allclose(rec['normal'], b_unit)                       # outlined on the plane normal to b
        loops[cid].append(dict(points=ring, length=2*np.pi*15, burgers_type='<0001>', n_sia=population))
        hulls.setdefault(cid, []).append('parent hull')
    monkeypatch.setattr(interface, '_emit_projected_loop', emit)
    monkeypatch.setattr('savi.samuh.parent_resultant_for_lines', lambda lines, s: dict(label='<c>'))
    rng = np.random.default_rng(3)
    lines = [dict(eq=SimpleNamespace(r=np.r_[rng.uniform(40, 60, 2), 50 + (3 if k % 2 else -3)]),
                  forceAlign=dict(type4_canonical=(2, 0, -2, 3))) for k in range(24)]
    pieces = [dict(burgers_type='1/6<20-23>', n_sia=population // 2, length=60.0, points=ring, loop_index=k) for k in (0, 1)]
    beside = dict(burgers_type='1/3<11-20>', n_sia=4, length=20.0, points=ring, loop_index=2)
    loops, hulls = {7: pieces + [beside]}, {7: ['h0', 'h1', 'h2']}
    cascade = dict(lat_param=A, lat_c=C, box=[200.0, 200.0, 200.0])
    if mode:
        cascade['hcp_dissociated_as'] = mode
    budget = dict(variant='<c>', vector_A=[0.0, 0.0, C], population=population + 4, basis=basis)
    out = interface._dissociated_parent(7, cascade, hulls, loops, dict(lines=lines), budget, _Table(), None, True,
                                        0.001, -0.2, False, 'sia', 'interstitial')
    return out, loops[7], hulls[7]


def test_dissociated_population_is_one_parent_loop_when_the_cut_holds_it(monkeypatch):
    full = round(np.pi * 15**2 * C / (math.sqrt(3) * A*A*C / 4))      # interstitials of a two-layer disc of that outline
    out, loops, hulls = _dissociated_case(monkeypatch, full)
    assert (out['accepted'], out['shown'], out['beside'], out['pieces']) == (True, 'parent', 4, 2)
    assert [lp['burgers_type'] for lp in loops] == ['1/3<11-20>', '<0001>'] and hulls == ['h2', 'parent hull']
    parent = loops[1]['dissociated']
    assert parent['parent'] == '<c>' and len(parent['pieces']) == 2 and [lp['loop_index'] for lp in loops] == [0, 1]


def test_a_one_layer_population_is_not_given_a_two_layer_parent(monkeypatch):
    full = round(np.pi * 15**2 * C / (math.sqrt(3) * A*A*C / 4))
    out, loops, hulls = _dissociated_case(monkeypatch, full // 2)
    assert (out['accepted'], out['reason']) == (False, 'cut_does_not_hold_the_population')
    assert [lp['burgers_type'] for lp in loops] == ['1/6<20-23>', '1/6<20-23>', '1/3<11-20>'] and hulls == ['h0', 'h1', 'h2']


def test_partial_mode_keeps_the_partial_loops_and_names_their_parent(monkeypatch):
    full = round(np.pi * 15**2 * C / (math.sqrt(3) * A*A*C / 4))
    out, loops, hulls = _dissociated_case(monkeypatch, full, mode='partials')
    assert (out['accepted'], out['shown']) == (True, 'partials') and hulls == ['h0', 'h1', 'h2']
    assert [lp['burgers_type'] for lp in loops] == ['1/6<20-23>', '1/6<20-23>', '1/3<11-20>']
    assert loops[0]['partial_of']['burgers_type'] == '<0001>' and loops[0]['partial_of']['pieces'] == 2
    assert 'partial_of' not in loops[2]


def test_overlapping_cuts_keep_their_measured_rims_in_both_modes(monkeypatch):
    from savi import hcp_rim
    from savi.cascade_to_json import rim_drawn_as

    full = round(np.pi * 15**2 * C / (math.sqrt(3) * A*A*C / 4))
    monkeypatch.setattr(hcp_rim, 'parent_axis_share', lambda *args: 0.63)
    monkeypatch.setattr(hcp_rim, 'single_cut_coverage', lambda *args, **kw: dict(repeated_column=True))
    for mode in ('parent', 'partials'):
        result, loops, hulls = _dissociated_case(monkeypatch, full, mode, basis='pair_field')
        assert result['reason'] == 'overlapping_cuts_weak_parent_axis'
        assert not result['accepted']
        assert len(loops) == len(hulls) == 3
        assert all('partial_of' not in lp for lp in loops)
        assert 'overlapping' in rim_drawn_as(dict(dissociated=result))
    monkeypatch.setattr(hcp_rim, 'single_cut_coverage', lambda *args, **kw: dict(repeated_column=False))
    result, _, _ = _dissociated_case(monkeypatch, full, basis='pair_field')
    assert result['accepted']


def test_parent_axis_uses_individual_periodic_displacements():
    from savi.hcp_rim import parent_axis_share
    frame = dict(box=[20.] * 3, coords=[], co_defects=[])
    for i in range(8):
        frame['coords'].extend([[10., 10., 19.5, 0, 2, 0],
                                [10. + (-1)**i, 10., 0.5, 1, 2, 0]])
        frame['co_defects'].append(len(frame['coords']))
    assert math.isclose(parent_axis_share(frame, '2', np.array([0., 0., 1.])), 1 / math.sqrt(2))
    assert parent_axis_share(frame, '3', np.array([0., 0., 1.])) is None


def test_basal_c_rim_opens_only_at_a_registered_one_layer_patch():
    from savi.hcp_axial_rim import axial_segments

    a, c = 3., 4.8
    centre = np.array([30., 30.*np.sqrt(3), 30.])
    theta = np.linspace(0, 2*np.pi, 97)
    points = centre + 6*a*np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    for transformed in (False, True):
        frame = dict(lat_param=a, lat_c=c, box=[90., 60.*np.sqrt(3), 90.],
                     coords=[], co_defects=[], clusters={'1': []}, origin=[0., 0., 0.])
        for i in range(-12, 13):
            for j in range(-10, 11):
                offset = a*np.array([i+j/2, np.sqrt(3)*j/2, 0.])
                radius = np.linalg.norm(offset)
                patch = transformed and offset[0] > a and radius > 4.5*a
                if radius > (7*a if patch else 6*a):
                    continue
                for layer in range(1 if patch else 2):
                    site = centre + offset + layer*np.array([a/2, a*np.sqrt(3)/6, c/2])
                    axis = np.array([a/2, a*np.sqrt(3)/6, c/2]) if patch else np.array([0., 0., c/2])
                    for pos, kind in ((site, 0), (site-.25*axis, 1), (site+.25*axis, 1)):
                        frame['clusters']['1'].append(len(frame['coords']))
                        frame['coords'].append([*pos, kind, 1, 1])
                    frame['co_defects'].append(len(frame['coords']))
        rec = axial_segments(frame, '1', dict(points=points, coord_indices=frame['clusters']['1']))
        if not transformed:
            assert rec is None
            continue
        assert {seg['cls'] for seg in rec['segments']} == {'half', 'c'}
        banks = [np.asarray(seg['points']) for seg in rec['segments'] if seg['cls'] == 'half']
        assert len(banks) == 2
        np.testing.assert_allclose(banks[0][[0,-1]], banks[1][[0,-1]])
        assert not np.array_equal(banks[0], banks[1])
        for seg in rec['segments']:
            poly = np.asarray(seg['points'])
            assert not seg['closed']
            assert math.isclose(seg['length'], np.linalg.norm(np.diff(poly, axis=0), axis=1).sum())
            if seg['cls'] == 'half':
                assert np.median(poly[:, 0]) > centre[0]


def test_single_row_of_tilted_crowdions_has_no_partial_banks():
    from savi.hcp_axial_rim import _fault_surfaces
    row = np.c_[np.arange(12)*A, np.zeros(12), np.zeros(12)]
    assert not _fault_surfaces(row, np.full(12, 'h1'), A, C)
    separated = np.vstack((row, row+[0, A, 2*C]))
    assert not _fault_surfaces(separated, np.full(24, 'h1'), A, C)


def test_signed_fault_domains_share_nodes_with_the_compact_core():
    from collections import Counter
    from savi.hcp_axial_network import network

    # Two adjacent basal fault domains at the northern edge of one compact ring.
    theta = np.linspace(0, 2 * np.pi, 97)
    ring = np.column_stack((8*np.cos(theta), 8*np.sin(theta), np.zeros_like(theta)))
    ds = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    xyz = np.array([[x, y, 0.] for x in range(-4, 5) for y in range(6, 10)])
    plus = xyz[:, 0] >= 0
    record = dict(core=ring[:-1], stacking=np.column_stack((xyz, np.where(plus, 1, -1))))
    names = np.where(plus, 'h1', 'h0')
    pieces, context = network(ring, ds, xyz, names, 1., 1.6, record, np.ones(len(ds), bool))
    assert context == []
    for piece in pieces:
        assert piece['display_points'][::len(piece['display_points'])-1] == [piece['points'][0], piece['points'][-1]]
    assert Counter(s['cls'] for s in pieces) == {'p': 1, 'half': 4, 'c': 1}
    ends = Counter(tuple(q) for s in pieces for q in (s['points'][0], s['points'][-1]))
    assert sorted(ends.values()) == [3, 3, 3, 3]
    for s in pieces:
        assert np.isclose(s['length'], np.linalg.norm(np.diff(s['points'], axis=0), axis=1).sum())


def test_diffuse_disc_boundary_requires_layer_support_and_adds_no_line():
    from savi.hcp_axial_network import network

    angle = np.linspace(0, 2*np.pi, 97)
    ring = np.column_stack((8*np.cos(angle), 8*np.sin(angle), np.zeros_like(angle)))
    ds = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    base = ring[:-1]
    wide = base[base[:, 0] > 0]
    raw = dict(core=np.vstack((base, wide+[0,0,5], wide-[0,0,5])))
    names = np.full(len(base), 'c')
    lines, boundary = network(ring, ds, base, names, 1., 1.6, raw, np.ones(len(ds),bool))
    unsupported, empty = network(ring, ds, base, names, 1., 1.6, raw, np.zeros(len(ds),bool))
    assert lines == unsupported and empty == []
    assert len(lines) == len(boundary) == 1 and lines[0]['cls'] == 'c'
    assert np.allclose(boundary[0][0], lines[0]['points'][-1])
    assert np.allclose(boundary[0][-1], lines[0]['points'][0])


def test_rim_display_removes_sub_lattice_kinks_and_preserves_junctions():
    from savi.hcp_axial_network import display_path

    points = np.asarray([[i, (i % 2)*.4, .3*i] for i in range(10)])
    smooth = np.asarray(display_path(points, 2.))
    assert np.array_equal(smooth[[0,-1]], points[[0,-1]])
    assert np.linalg.norm(np.diff(smooth,axis=0),axis=1).sum() < np.linalg.norm(np.diff(points,axis=0),axis=1).sum()
