"""Rim line model of HCP partials for display (savi/hcp_partial_rims.py)."""
import numpy as np

from savi.hcp_partial_rims import HCP_PARTIAL_MERGE_A, loop_partial_rims, rim_partials

A = 2.935          # Ti
R = 15.0


def _rim(n=48):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([R * np.cos(t), R * np.sin(t), np.zeros(n)])


def _measured(t0, t1, radial, height, n=60, noise=1.0, seed=0, centre=(0, 0, 0)):
    """A jagged measured path beside the rim from angle t0 to t1 at the given offsets."""
    rng = np.random.default_rng(seed)
    t = np.linspace(t0, t1, n) + rng.normal(0, 0.02, n)
    r = R + radial + rng.uniform(-noise, noise, n)
    z = height + rng.uniform(-noise, noise, n)
    return np.column_stack([r * np.cos(t), r * np.sin(t), z]) + np.asarray(centre, float)


def _branch(points, kind='c/2+p', line_id=0, method='reciprocal_bond_circuits'):
    return dict(points=points.tolist(), burgers_type=kind, burgers_vector=[1.0, 0.0, 2.3], line_id=line_id, method=method)


def _ideal_distance(points, radial, height):
    return np.hypot(np.hypot(points[:, 0], points[:, 1]) - (R + radial), points[:, 2] - height)


def test_partial_runs_alongside_the_rim_at_its_measured_offset():
    M = rim_partials(_rim(), [_branch(_measured(0.3, 1.9, -2.0, 5.0))], A, normal=[0, 0, 1])
    assert len(M['partials']) == 1
    p = M['partials'][0]
    assert _ideal_distance(p['points'][1:-1], -2.0, 5.0).max() < 0.8    # the jagged path had +-1 A of scatter
    assert abs(p['offset_radial_A'] + 2.0) < 0.5 and abs(p['offset_normal_A'] - 5.0) < 0.5
    turn = np.diff(np.unwrap(np.arctan2(p['points'][:, 1], p['points'][:, 0])))
    assert (turn > 0).all()                                             # it runs one way along the rim, no doubling back
    body = float(np.linalg.norm(np.diff(p['points'][1:-1], axis=0), axis=1).sum())
    assert abs(body - 1.6 * (R - 2.0)) < 4.0 and not p['closed']


def test_measured_stations_are_not_extended_beyond_their_rim_cells():
    M = rim_partials(_rim(), [_branch(_measured(0.3, 1.9, -2.0, 5.0))], A, normal=[0, 0, 1])
    ang = np.arctan2(M['partials'][0]['points'][:, 1], M['partials'][0]['points'][:, 0])
    assert ang.min() > 0.3 - A / R and ang.max() < 1.9 + A / R


def test_rim_is_divided_into_split_spans_and_compact_runs():
    M = rim_partials(_rim(), [_branch(_measured(0.3, 1.9, -2.0, 5.0)), _branch(_measured(0.3, 1.9, 1.0, -4.0, seed=1), line_id=1)],
                     A, normal=[0, 0, 1])
    assert len(M['split_spans']) == 1 and len(M['compact_runs']) == 1
    assert M['split_spans'][0]['state'] == 'pair' and M['split_spans'][0]['partials'] == [0, 1]
    total = M['split_length'] + sum(x['length'] for x in M['compact_runs'])
    assert abs(total - M['rim_length']) < 1e-6
    assert abs(M['split_length'] - 1.6 * R) < 2 * A


def test_one_partial_alone_is_a_single_span():
    M = rim_partials(_rim(), [_branch(_measured(0.3, 1.9, -2.0, 5.0))], A, normal=[0, 0, 1])
    assert M['split_spans'][0]['state'] == 'single'


def _on_rim(point):
    return abs(np.hypot(point[0], point[1]) - R) < 0.2 and abs(point[2]) < 1e-9


def test_partial_leaves_and_rejoins_the_rim_at_the_ends_of_its_stretch():
    M = rim_partials(_rim(), [_branch(_measured(0.3, 1.9, -2.0, 5.0))], A, normal=[0, 0, 1])
    p = M['partials'][0]
    assert p['ends'] == ['rim', 'rim'] and _on_rim(p['points'][0]) and _on_rim(p['points'][-1])


def test_rim_stays_whole_where_only_one_partial_of_a_pair_was_measured():
    M = rim_partials(_rim(), [_branch(_measured(0.3, 1.9, -2.0, 5.0))], A, normal=[0, 0, 1])
    assert len(M['rim_runs']) == 1 and abs(M['rim_drawn_length'] - M['rim_length']) < 1e-6
    assert np.allclose(M['rim_runs'][0]['points'][0], M['rim_runs'][0]['points'][-1])


def test_two_partials_stand_for_the_rim_and_meet_it_where_it_resumes():
    M = rim_partials(_rim(), [_branch(_measured(0.3, 1.9, -2.0, 5.0)), _branch(_measured(0.3, 1.9, 1.0, -4.0, seed=1), line_id=1)],
                     A, normal=[0, 0, 1])
    assert len(M['rim_runs']) == 1
    assert abs(M['rim_drawn_length'] + M['split_length'] - M['rim_length']) < 1e-6
    run = M['rim_runs'][0]['points']
    for p in M['partials']:                           # each partial ends exactly where the drawn rim ends
        assert all(e in ('rim', 'node') for e in p['ends'])
        for end in (p['points'][0], p['points'][-1]):
            assert min(np.linalg.norm(end - run[0]), np.linalg.norm(end - run[-1])) < 1e-6


def test_partials_meeting_end_to_end_share_a_node():
    first = _branch(_measured(0.3, 1.1, -2.0, 5.0))
    second = _branch(_measured(1.1, 1.9, -2.0, 5.0, seed=6), kind='c/2', line_id=1)
    under = _branch(_measured(0.3, 1.9, 1.0, -4.0, seed=1), line_id=2)
    M = rim_partials(_rim(), [first, second, under], A, normal=[0, 0, 1])
    a, b = M['partials'][0], M['partials'][1]
    assert a['ends'][1] == 'node' and b['ends'][0] == 'node' and np.allclose(a['points'][-1], b['points'][0])
    inner = [n for n in M['nodes'] if not n['on_rim']]
    assert len(inner) == 1 and inner[0]['partials'] == [0, 1]


def test_two_paths_of_one_partial_lying_together_are_one_partial():
    close = HCP_PARTIAL_MERGE_A * A * 0.4
    M = rim_partials(_rim(), [_branch(_measured(0.3, 1.5, -2.0, 5.0)), _branch(_measured(1.0, 2.4, -2.0, 5.0 + close, seed=2), line_id=1)],
                     A, normal=[0, 0, 1])
    assert len(M['partials']) == 1 and M['partials'][0]['line_ids'] == [0, 1]
    ang = np.arctan2(M['partials'][0]['points'][:, 1], M['partials'][0]['points'][:, 0])
    assert ang.min() < 0.5 and ang.max() > 2.2                           # the pooled partial covers both stretches


def test_two_partials_apart_stay_two():
    M = rim_partials(_rim(), [_branch(_measured(0.3, 1.9, -2.0, 5.0)), _branch(_measured(0.3, 1.9, -2.0, -5.0, seed=3), line_id=1)],
                     A, normal=[0, 0, 1])
    assert len(M['partials']) == 2


def test_field_track_on_a_bond_circuit_partial_is_recorded_not_drawn_twice():
    track = _branch(_measured(0.8, 1.2, -2.0, 5.0, n=10, noise=0.3, seed=4), kind='1/3<10-10>', line_id=7, method=None)
    M = rim_partials(_rim(), [track, _branch(_measured(0.3, 1.9, -2.0, 5.0), line_id=2)], A, normal=[0, 0, 1])
    assert len(M['partials']) == 1 and M['partials'][0]['burgers_type'] == 'c/2+p'
    assert M['partials'][0]['same_line_field_tracks'] == [dict(line_id=7, burgers_type='1/3<10-10>')]


def test_path_far_from_the_rim_is_left_as_measured():
    far = _branch(_measured(0.3, 1.9, -2.0, 5.0, centre=(0, 0, 60.0)), line_id=5)
    assert rim_partials(_rim(), [far], A, normal=[0, 0, 1]) is None
    M = rim_partials(_rim(), [far, _branch(_measured(0.3, 1.9, -2.0, 5.0), line_id=6)], A, normal=[0, 0, 1])
    assert M['unplaced'] == [5] and len(M['partials']) == 1


def test_partial_measured_all_the_way_round_is_closed():
    M = rim_partials(_rim(), [_branch(_measured(0.0, 2 * np.pi, -2.0, 5.0, n=200))], A, normal=[0, 0, 1])
    p = M['partials'][0]
    assert p['closed'] and np.allclose(p['points'][0], p['points'][-1]) and p['ends'] == [None, None]
    assert M['compact_runs'] == [] and abs(p['length'] - 2 * np.pi * (R - 2.0)) < 6.0


def test_path_across_the_seam_of_the_rim_is_one_stretch():
    M = rim_partials(_rim(), [_branch(_measured(-0.6, 0.7, -2.0, 5.0))], A, normal=[0, 0, 1])
    assert len(M['partials']) == 1 and len(M['split_spans']) == 1
    assert _ideal_distance(M['partials'][0]['points'][1:-1], -2.0, 5.0).max() < 0.8


def test_periodic_image_of_the_measured_path_is_used():
    box = [200.0, 200.0, 200.0]
    shifted = _branch(_measured(0.3, 1.9, -2.0, 5.0) + np.array([200.0, 0.0, -200.0]))
    M = rim_partials(_rim(), [shifted], A, normal=[0, 0, 1], box=box)
    assert M is not None and _ideal_distance(M['partials'][0]['points'][1:-1], -2.0, 5.0).max() < 0.8


def test_same_result_on_every_run():
    b = [_branch(_measured(0.3, 1.9, -2.0, 5.0)), _branch(_measured(0.3, 1.9, 1.0, -4.0, seed=1), line_id=1)]
    M1, M2 = rim_partials(_rim(), b, A, normal=[0, 0, 1]), rim_partials(_rim(), b, A, normal=[0, 0, 1])
    assert all(np.array_equal(p['points'], q['points']) for p, q in zip(M1['partials'], M2['partials']))


def test_record_level_models_follow_the_parent_named_by_each_partial():
    b = dict(_branch(_measured(0.3, 1.9, -2.0, 5.0)), closed=False, parent=dict(cluster='4', loop_list_index=0))
    orphan = dict(_branch(_measured(0.3, 1.9, -2.0, 5.0), line_id=9), closed=False)
    rec = dict(structure='hcp', lat_param=A, box=[200.0, 200.0, 200.0],
               loops={4: [dict(points=_rim(), loop_index=0, projection=dict(normal=[0, 0, 1]))]},
               hcp_partial_analysis=dict(branches=[b, orphan]))
    models = loop_partial_rims(rec)
    assert list(models) == [('4', 0)] and models[('4', 0)]['partials'][0]['line_ids'] == [0]


def test_export_draws_the_placed_partial_and_keeps_the_measured_stations():
    from savi.cascade_to_json import _hcp_placed_partials, hcp_partial_rims_for_export
    measured = _measured(0.3, 1.9, -2.0, 5.0)
    twin = _measured(0.3, 1.9, -2.0, 5.3, seed=5)
    rec = dict(structure='hcp', lat_param=A, box=[200.0, 200.0, 200.0],
               loops={4: [dict(points=_rim(), loop_index=0, burgers_type='1/3<11-23>', projection=dict(normal=[0, 0, 1]))]},
               hcp_partial_analysis=dict(branches=[
                   dict(_branch(measured), closed=False, parent=dict(cluster='4', loop_list_index=0)),
                   dict(_branch(twin, line_id=1), closed=False, parent=dict(cluster='4', loop_list_index=0))]))
    placed, pooled = _hcp_placed_partials(rec)
    assert list(placed) == [0] and pooled == {1}
    rims = hcp_partial_rims_for_export(rec)
    assert len(rims) == 1 and rims[0]['clusterId'] == '4' and len(rims[0]['splitSpans']) == 1
    assert abs(rims[0]['splitLength'] + sum(x['length'] for x in rims[0]['compactRuns']) - rims[0]['rimLength']) < 1e-6


def test_context_outline_cannot_project_a_measured_partial():
    from savi.hcp_partial_rims import loop_partial_rims
    branch = dict(_branch(_measured(.3,1.9,-2.,5.)), closed=False, parent=dict(cluster='4',loop_list_index=0))
    loop = dict(points=_rim(), loop_index=0, projection=dict(normal=[0,0,1]))
    frame = dict(lat_param=A, box=[200.]*3, loops={4:[loop]}, hcp_partial_analysis=dict(branches=[branch]))
    assert loop_partial_rims(frame)
    loop['collective'] = dict(verdict='not collective')
    assert not loop_partial_rims(frame)
    del loop['collective']
    loop['small_unread'] = dict(interstitials=5)
    assert not loop_partial_rims(frame)
