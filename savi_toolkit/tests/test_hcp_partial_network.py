"""HD-005: the linked network of measured HCP partial lines (savi/hcp_partial_network.py)."""
import numpy as np
import pytest
from savi.hcp_partial_network import (BASAL_PARTIAL, beside_contour, build_network, cascade_partial_networks,
                                      counts_basal, measured_branches, network_drawing, path_length, smooth,
                                      vector_name)

A, C = 3.234, 5.168
P1 = np.array([0.0, A / np.sqrt(3), 0.0])                           # p along y
P2 = np.array([-A / 2, -A / (2 * np.sqrt(3)), 0.0])
P3 = np.array([A / 2, -A / (2 * np.sqrt(3)), 0.0])                  # P1 + P2 + P3 = 0


def line(i, start, end, b, kind='1/3<10-10>', n=40, wobble=0.0, status='bond_circuit_measured', cluster=1):
    t = np.linspace(0, 1, n)[:, None]
    pts = np.asarray(start, float) + t * (np.asarray(end, float) - np.asarray(start, float))
    if wobble:
        pts = pts + wobble * np.sin(np.arange(n) * 1.7)[:, None] * np.array([0.0, 0.0, 1.0])
    return dict(line_id=i, burgers_type=kind, burgers_vector=list(map(float, b)), points=pts.tolist(), scan_axis=0,
                status=status, closed=False, cluster_id=cluster)


def test_smoothing_keeps_the_ends_and_shortens_a_zigzag():
    pts = np.array(line(0, [0, 0, 0], [60, 0, 0], P1, wobble=1.5)['points'])
    out = smooth(pts, 2.0 * A)
    assert np.allclose(out[0], pts[0]) and np.allclose(out[-1], pts[-1])
    assert path_length(out) < 0.8 * path_length(pts)
    assert path_length(out) == pytest.approx(60.0, rel=0.05)


def test_vector_names():
    assert vector_name(P1, A, C) == 'p'
    assert vector_name([0, 0, C / 2], A, C) == 'c/2'
    assert vector_name(P1 + [0, 0, C / 2], A, C) == 'c/2+p'
    assert vector_name([0, 0, 0], A, C) == '0'
    # full set: the vectors of two partials closer than a mesh cell, and the prismatic partial of the field scan
    assert vector_name(P1 - P2, A, C) == 'a' and vector_name(2 * P1, A, C) == '2p'
    assert vector_name(P1 - P2 + [0, 0, C / 2], A, C) == 'c/2+a' and vector_name(2 * P1 + [0, 0, C / 2], A, C) == 'c/2+2p'
    assert vector_name(1.5 * P1, A, C) == '1/2<10-10>' and vector_name(P1 - P2 + P1, A, C) == 'a+p'


def test_three_partials_meeting_at_a_point_conserve_the_burgers_vector():
    # all three run towards +x, so two arrive at the node and one leaves: b1 + b2 = b3
    node = [50.0, 50.0, 50.0]
    net = build_network([line(1, [10, 30, 50], node, P1), line(2, [10, 70, 50], node, P2),
                         line(3, node, [90, 50, 50], P1 + P2)], A, C)
    assert len(net['lines']) == 3 and len(net['nodes']) == 1
    n = net['nodes'][0]
    assert n['kind'] == 'measured' and sorted(n['lines']) == [0, 1, 2]
    assert n['residual_type'] == '0' and n['residual_A'] < 1e-6
    assert net['free_ends'] == 3


def test_a_node_with_an_arm_missing_names_that_arm():
    node = [50.0, 50.0, 50.0]
    net = build_network([line(1, [10, 30, 50], node, P1), line(3, node, [90, 50, 50], P1 + P2)], A, C)
    # two lines of different vectors meeting: they are not one line, and the arm that is missing is p
    assert len(net['lines']) == 2 and net['nodes'][0]['residual_type'] == 'p'


def test_the_same_line_measured_twice_is_counted_once():
    a = line(1, [10, 50, 50], [70, 50, 50], P1)
    b = line(2, [12, 50.8, 50], [68, 50.8, 50], P1, status='field_measured')       # 0.8 A away, same vector
    net = build_network([a, b], A, C)
    assert len(net['lines']) == 1 and net['lines'][0]['bond_circuits']
    assert net['lines'][0]['also'] == [2] and net['absorbed']
    assert sum(net['length'].values()) == pytest.approx(60.0, rel=0.03)


def test_two_stretches_of_one_line_are_joined_and_measured_once():
    net = build_network([line(1, [10, 50, 50], [40, 50, 50], P1), line(2, [40.5, 50, 50], [80, 50, 50], P1)], A, C)
    assert len(net['lines']) == 1 and sorted(net['lines'][0]['line_ids']) == [1, 2]
    assert net['lines'][0]['length'] == pytest.approx(70.0, rel=0.03) and not net['nodes']


def test_a_gap_is_bridged_only_where_the_missing_arm_is_a_partial():
    # same vector, 8 A apart: the line continues across the gap; both stretches end on the point between them, and
    # the part beyond the last stations is stated as inferred
    net = build_network([line(1, [10, 50, 50], [40, 50, 50], P1), line(2, [48, 50, 50], [80, 50, 50], P1)], A, C)
    bridged = [n for n in net['nodes'] if n['kind'] == 'bridged']
    assert len(bridged) == 1 and bridged[0]['residual_type'] == '0'
    assert sum(net['length'].values()) == pytest.approx(70.0, rel=0.02)
    assert sum(net['inferred_length'].values()) == pytest.approx(8.0, abs=0.5)
    for ln in net['lines']:
        assert min(np.linalg.norm(np.array(ln['points'])[[0, -1]] - bridged[0]['point'], axis=1)) < 1e-6
    # a left-over vector that is a named one (here a full a): the two ends meet and the node names the arm
    net = build_network([line(1, [10, 50, 50], [40, 50, 50], P1), line(2, [48, 50, 50], [80, 50, 50], P1 + [A, 0, 0],
                                                                    kind='other')], A, C)
    node, = net['nodes']
    assert node['kind'] == 'bridged' and node['residual_type'] == 'a' and net['free_ends'] == 2
    # a left-over vector that is none of the named ones: not bridged
    net = build_network([line(1, [10, 50, 50], [40, 50, 50], P1), line(2, [48, 50, 50], [80, 50, 50], P1 + [0.7, 0.3, 0.9],
                                                                    kind='other')], A, C)
    assert not net['nodes'] and net['free_ends'] == 4


def test_the_drawing_is_opt_in_and_perfect_dissociated_reads_kept_lines(monkeypatch):
    br = [line(1, [10, 50, 50], [70, 50, 50], P1)]
    partial = dict(structure='hcp', lat_param=A, lat_c=C, hcp_partial_analysis=dict(branches=br))
    kept = dict(structure='hcp', lat_param=A, lat_c=C, hcp_perfect_mode='dissociated', hcp_partial_lines=dict(branches=br))
    monkeypatch.delenv('SAVI_HCP_PARTIAL_DRAW', raising=False)
    assert not network_drawing(partial)
    monkeypatch.setenv('SAVI_HCP_PARTIAL_DRAW', 'network')
    assert network_drawing(partial) and network_drawing(kept)
    assert not network_drawing(dict(structure='hcp')) and not network_drawing(dict(partial, structure='fcc'))
    assert measured_branches(kept) == br and counts_basal(partial) and not counts_basal(kept)
    nets = cascade_partial_networks(kept)
    assert list(nets) == ['1'] and nets['1']['lines'][0]['burgers_type'] == BASAL_PARTIAL


def _three(cluster=1):
    node = [50.0, 50.0, 50.0]
    half = P1 + [0, 0, C / 2]
    return [line(1, [10, 30, 50], node, P1, cluster=cluster), line(2, [10, 70, 50], node, half - P1, kind='c/2', cluster=cluster),
            line(3, node, [90, 50, 50], half, kind='c/2+p', cluster=cluster)]




def test_a_line_filed_under_a_neighbouring_cluster_without_a_contour_joins_the_loop_it_touches():
    from savi.hcp_partial_network import group_branches
    main = [line(1, [10, 50, 50], [40, 50, 50], P1, cluster=1)]
    stray = line(2, [46, 50, 50], [80, 50, 50], P1, cluster=7)            # 6 A beyond the end of line 1
    far = line(3, [10, 150, 50], [40, 150, 50], P1, cluster=8)
    assert sorted(group_branches(main + [stray, far], A)) == ['1', '7', '8']              # unchanged without the loops
    groups = group_branches(main + [stray, far], A, with_loops={'1'})
    assert sorted(groups) == ['1', '8'] and [b['line_id'] for b in groups['1']] == [1, 2]
    assert groups['1'][1]['filed_under'] == '7'
    cascade = dict(structure='hcp', lat_param=A, lat_c=C, loops={1: [dict(loop_index=0)], 7: []},
                   hcp_partial_analysis=dict(branches=main + [stray, far]))
    nets = cascade_partial_networks(cascade)
    assert sorted(nets) == ['1', '8'] and len(nets['1']['lines']) == 2
    node, = nets['1']['nodes']                                                 # the two meet across the 6 A gap
    assert node['kind'] == 'bridged' and node['residual_type'] == '0' and nets['1']['free_ends'] == 2
    assert sum(nets['1']['length'].values()) == pytest.approx(70.0, rel=0.02)     # the lines run on to where they meet
    assert sum(nets['1']['inferred_length'].values()) == pytest.approx(6.0, abs=0.5)
    # a cluster with its own contour keeps its lines
    assert sorted(group_branches(main + [stray], A, with_loops={'1', '7'})) == ['1', '7']


CP = P1 + [0, 0, C]                                                  # c+p
HALF = P1 + [0, 0, C / 2]                                            # c/2+p, the same p
CZ = np.array([0.0, 0.0, C / 2])                                     # c/2


def test_a_free_end_reaches_a_node_whose_left_over_it_carries():
    # the bar (p) and one half of the end line (c+p) meet; the other half stops 8 A short of them
    node = [50.0, 50.0, 50.0]
    other = CP - P2                                                  # what leaves: c+p of the other variant
    net = build_network([line(1, [20, 50, 50], node, CP, kind='c+p'), line(2, [50, 20, 50], node, -P2, n=30),
                         line(3, [58, 50, 50], [90, 50, 50], other, kind='c+p')], A, C)
    n, = net['nodes']
    assert n['kind'] == 'measured' and n['joined'] == 1 and sorted(n['lines']) == [0, 1, 2]
    assert n['residual_type'] == '0' and net['free_ends'] == 3
    assert sum(net['inferred_length'].values()) == pytest.approx(8.0, abs=0.5)


def test_two_nodes_whose_left_overs_cancel_are_joined_by_the_line_they_require():
    # p and c+p meet at each of two nodes 9 A apart; between them the undissociated c+a is not measured
    a_vec = np.array([A, 0.0, 0.0])
    ca = a_vec + [0, 0, C]
    p_a, p_b = P3, a_vec - P3                                        # p_a + p_b = a, both of length a/sqrt(3)
    n1, n2 = [50.0, 50.0, 50.0], [59.0, 50.0, 50.0]
    net = build_network([line(1, [20, 30, 50], n1, ca - p_a, kind='c+p'), line(2, [20, 70, 50], n1, p_a),
                         line(3, n2, [90, 30, 50], ca - p_b, kind='c+p'), line(4, n2, [90, 70, 50], p_b)], A, C)
    assert vector_name(ca - p_a, A, C) == 'c+p' and vector_name(p_b, A, C) == 'p'
    assert len(net['nodes']) == 2 and all(n['residual_type'] == '0' for n in net['nodes'])
    link, = net['links']
    assert link['name'] == 'c+a' and link['burgers_type'] == '1/3<11-23>' and sorted(link['nodes']) == [0, 1]
    assert link['length'] == pytest.approx(9.0, abs=0.1)
    assert net['inferred_length'] == {'1/3<11-23>': pytest.approx(9.0, abs=0.1)}
    assert net['length']['1/3<11-23>'] == pytest.approx(9.0, abs=0.1)        # a line the nodes require, stated as inferred


def test_partials_beside_a_c_plus_p_line_are_its_detail_and_are_not_counted_again():
    whole = line(1, [10, 50, 50], [70, 50, 50], CP, kind='c+p')
    one = line(2, [15, 56, 53], [45, 56, 53], HALF, kind='c/2+p', status='field_measured')      # 7 A to one side
    two = line(3, [30, 44, 47], [65, 44, 47], CZ, kind='c/2', status='field_measured')          # 7 A to the other
    wrong = line(4, [15, 56, 47], [45, 56, 47], P2 + [0, 0, C / 2], kind='c/2+p', status='field_measured')  # another p
    far = line(5, [10, 90, 50], [70, 90, 50], CZ, kind='c/2', status='field_measured')
    net = build_network([whole, one, two, wrong, far], A, C)
    by = {l['line_ids'][0]: l for l in net['lines']}
    assert by[2]['resolved_of'] == by[1]['index'] and by[3]['resolved_of'] == by[1]['index']
    assert 'resolved_of' not in by[4] and 'resolved_of' not in by[5] and 'resolved_of' not in by[1]
    assert net['length']['c+p'] == pytest.approx(60.0, rel=0.02)
    assert net['resolved_length'] == {'c/2+p': pytest.approx(30.0, rel=0.15), 'c/2': pytest.approx(35.0, rel=0.15)}
    for k in (2, 3):                                                 # each closes onto the c+p line at both ends
        ends = np.array(by[k]['points'])[[0, -1]]
        assert np.allclose(ends[:, 1:], 50.0, atol=0.3) and by[k]['inferred_length'] > 10.0
    assert net['length']['c/2+p'] == pytest.approx(30.0, rel=0.03) and net['length']['c/2'] == pytest.approx(60.0, rel=0.03)
    assert net['free_ends'] == 6                                     # of the three lines that stand on their own




def test_the_circuit_tracer_keeps_c_plus_p_only_with_the_switch(monkeypatch):
    from savi import hcp_bond_partials as bond
    monkeypatch.delenv('SAVI_HCP_PARTIAL_DRAW', raising=False)
    assert (6, 12) not in bond._families() and set(bond._families()) == {(0, 12), (3, 0), (3, 12)}
    monkeypatch.setenv('SAVI_HCP_PARTIAL_DRAW', 'network')
    assert bond._families()[6, 12] == ('c+p', 'c+p')
    # and the whole vectors, the short stretch a c+a loop keeps where its c+p and p lines meet
    assert bond._families()[6, 36] == ('c+a', '1/3<11-23>') and bond._families()[6, 0] == ('c', '<0001>')
    assert len(bond._families()) == 10                              # with the four pair closures of the full set


def _ring(centre, radius, n=48, z=50.0):
    t = np.linspace(0.0, 2 * np.pi, n + 1)
    P = np.column_stack([centre[0] + radius * np.cos(t), centre[1] + radius * np.sin(t), np.full(n + 1, z)])
    P[-1] = P[0]
    return P


def test_the_parent_rim_is_the_loops_own_line_only_where_no_line_with_c_runs_beside_it():
    from savi.hcp_partial_network import parent_rim
    rim = _ring([50, 50], 30)                                        # 188 A round
    # a c/2+p line beside the right half of the rim (x > 50), 6 A inside it; a p line beside the left half
    t = np.linspace(-np.pi / 2, np.pi / 2, 40)
    right = np.column_stack([50 + 24 * np.cos(t), 50 + 24 * np.sin(t), np.full(40, 53.0)])
    left = np.column_stack([50 - 24 * np.cos(t), 50 + 24 * np.sin(t), np.full(40, 53.0)])
    net = dict(lines=[dict(points=right.tolist(), burgers_vector=HALF.tolist(), inferred=[]),
                      dict(points=left.tolist(), burgers_vector=P1.tolist(), inferred=[])], links=[])
    out = parent_rim(rim, net, A)
    assert out['rim_length'] == pytest.approx(2 * np.pi * 30, rel=0.01)
    stretch, = out['stretches']                                      # the left half, less what lies near the line's ends
    assert 0.25 < 1 - out['covered'] < 0.5 and out['length'] == pytest.approx(stretch['length'])
    assert np.asarray(stretch['points'])[:, 0].max() < 50.0
    # only p lines in the cluster: the loop stays whole
    whole = parent_rim(rim, dict(lines=net['lines'][1:], links=[]), A)
    assert whole['covered'] == 0.0 and whole['length'] == pytest.approx(whole['rim_length'])
    # lines with c all the way round: nothing of the loop is counted as its own line
    ring_line = dict(points=_ring([50, 50], 24, z=53.0).tolist(), burgers_vector=CP.tolist(), inferred=[])
    none = parent_rim(rim, dict(lines=[ring_line], links=[]), A)
    assert none['covered'] == 1.0 and none['length'] == 0.0 and none['stretches'] == []




def test_a_short_path_that_joins_nothing_is_a_fragment_and_is_not_counted(monkeypatch):
    from savi.cascade_to_json import hcp_partial_networks_for_export
    monkeypatch.setenv('SAVI_HCP_PARTIAL_DRAW', 'network')
    long_line = line(1, [10, 50, 50], [70, 50, 50], P1)
    stub = line(2, [30, 56, 50], [37, 56, 50], P2, n=10, status='field_measured')      # 7 A, another p, 6 A beside it
    net = build_network([long_line, stub], A, C)
    by = {l['line_ids'][0]: l for l in net['lines']}
    assert by[2].get('fragment') and not by[1].get('fragment')
    assert sum(net['length'].values()) == pytest.approx(60.0, rel=0.02) and net['free_ends'] == 2
    assert sum(net['fragment_length'].values()) == pytest.approx(7.0, rel=0.05)
    cascade = dict(structure='hcp', lat_param=A, lat_c=C, loops={}, hcp_partial_analysis=dict(branches=[long_line, stub]))
    exported, = hcp_partial_networks_for_export(cascade)
    reason = {l['line_ids'][0]: l['not_counted'] for l in exported['lines']}
    assert reason[2].startswith('fragment shorter than three lattice spacings')
    assert reason[1] is None                           # no contour in the cluster: the line is the report (full set)


def test_a_fitted_line_is_smooth_stays_on_its_stations_and_ends_where_told():
    from savi.hcp_partial_network import fit_line
    rng = np.random.default_rng(3)
    t = np.linspace(0.0, np.pi / 2, 120)
    arc = np.column_stack([40 * np.cos(t), 40 * np.sin(t), np.zeros(120)])              # a quarter circle, 62.8 A
    noisy = arc + rng.normal(0.0, 0.8, arc.shape) * [1, 1, 0]                           # stations hopping by 1.1 A (rms)
    noisy[[0, -1]] = arc[[0, -1]]
    out = fit_line(noisy, 0.4 * A)
    assert path_length(noisy) > 1.5 * 62.8 and path_length(out) == pytest.approx(62.8, rel=0.04)
    assert np.allclose(out[0], arc[0]) and np.allclose(out[-1], arc[-1])
    radius = np.hypot(out[:, 0], out[:, 1])
    assert np.abs(radius - 40).max() < 1.5                                              # on the line, not inside it
    turn = np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i', *(lambda d: (d[:-1], d[1:]))(
        np.diff(out, axis=0) / np.linalg.norm(np.diff(out, axis=0), axis=1)[:, None])), -1, 1)))
    assert turn.max() < 5.0                                                             # no kink between samples
    pinned = fit_line(noisy, 0.4 * A, start=[45.0, -5.0, 0.0], end=[-5.0, 45.0, 0.0])
    assert np.allclose(pinned[0], [45, -5, 0]) and np.allclose(pinned[-1], [-5, 45, 0])


HALF_C = np.array([0.0, 0.0, C / 2])
WHOLE_C = np.array([0.0, 0.0, C])


def traced(i, start, end, b, kind='1/3<10-10>', axis=0, n=40):
    return dict(line(i, start, end, b, kind=kind, n=n), status='bond_circuit_traced', method='reciprocal_bond_circuits',
                scan_axis=axis)


def field(i, start, end, b, kind, n=30):
    return dict(line(i, start, end, b, kind=kind, n=n), status='phase_measured')


def test_a_traced_path_is_part_of_the_network_only_where_it_connects_to_a_measured_line():
    node = [50.0, 50.0, 50.0]
    measured = [line(1, [10, 50, 50], node, P1), line(2, node, [90, 50, 50], -P2)]     # the node lacks an arm -P3
    arm = traced(0, node, [50, 90, 50], -P3, axis=1)                                   # the arm, by circuits alone
    loose = traced(1, [150, 150, 50], [190, 150, 50], P1)                              # touches nothing measured
    net = build_network(measured, A, C, traced=[arm, loose])
    assert [n['residual_type'] for n in net['nodes']] == ['0']
    kept, = [l for l in net['lines'] if l['traced_length'] > 0 and not l.get('unconnected')]
    assert kept['line_ids'] == ['t0'] and kept['traced_length'] == pytest.approx(40.0, abs=0.5)
    assert net['traced_length'] == {BASAL_PARTIAL: pytest.approx(80.0, abs=1.0)}
    # full set: a traced path that joins nothing stays where it is a line (three lattice spacings), marked so
    assert net['left_out'] == [] and len(net['lines']) == 4
    apart, = [l for l in net['lines'] if l.get('unconnected')]
    assert apart['line_ids'] == ['t1'] and apart['length'] == pytest.approx(40.0, abs=0.5)
    short = traced(1, [150, 150, 50], [156, 150, 50], P1, n=8)                         # under three lattice spacings
    net = build_network(measured, A, C, traced=[arm, short])
    assert len(net['lines']) == 3 and [(x['ids'], round(x['length'])) for x in net['left_out']] == [(['t1'], 6)]
    # without the traced paths the node names the missing arm, as before
    assert [n['residual_type'] for n in build_network(measured, A, C)['nodes']] == ['p']
    # a traced path over a stretch a measured line already covers adds only what lies beyond it
    longer = traced(0, [10, 50, 50], [80, 50, 50], P1)
    net = build_network([line(1, [10, 50, 50], [50, 50, 50], P1)], A, C, traced=[longer])
    one, = net['lines']
    assert one['length'] == pytest.approx(70.0, abs=1.0) and one['traced_length'] == pytest.approx(28.5, abs=2.0)   # from 0.75 a on


def test_a_field_track_of_a_line_with_half_c_beside_its_circuit_path_is_that_line_seen_again():
    path = line(1, [10, 50, 50], [90, 50, 50], P1 + HALF_C, kind='c/2+p')              # by circuits
    same = field(2, [30, 50 + 2 * A, 50], [60, 50 + 2 * A, 50], P1 + HALF_C, 'c/2+p')  # 2 a beside it, same vector
    with_p = field(3, [40, 50, 50 + 2 * A], [70, 50, 50 + 2 * A], HALF_C, 'c/2')       # reads the line and a p beside it
    far = field(4, [30, 50 + 5 * A, 50], [60, 50 + 5 * A, 50], P1 + HALF_C, 'c/2+p')   # 5 a away: another line
    basal = field(5, [30, 50 - 2 * A, 50], [60, 50 - 2 * A, 50], P1, BASAL_PARTIAL)    # no c/2: not this rule
    net = build_network([path, same, with_p, far, basal], A, C)
    assert sorted(l['line_ids'][0] for l in net['lines']) == [1, 4, 5]
    kept, = [l for l in net['lines'] if l['line_ids'] == [1]]
    assert sorted(kept['also']) == [2, 3] and kept['length'] == pytest.approx(80.0, abs=0.5)
    seen = {x['ids'][0]: x for x in net['absorbed'] if x.get('field_track')}
    assert not seen[2]['differs_by_p'] and seen[3]['differs_by_p'] and seen[3]['field_reads'] == 'c/2'
    # a path by circuits alone that the field has seen is a line of the network, also when it touches no other line
    alone = traced(0, [10, 50, 50], [90, 50, 50], P1 + HALF_C, kind='c/2+p')
    net = build_network([same, basal], A, C, traced=[alone])
    kept, = [l for l in net['lines'] if l['line_ids'] == ['t0']]
    assert kept['traced_length'] == 0 and kept['also'] == [2] and net['left_out'] == []
    apart, = [l for l in build_network([basal], A, C, traced=[alone])['lines'] if l.get('unconnected')]
    assert apart['line_ids'] == ['t0'] and apart['traced_length'] == pytest.approx(80.0, abs=0.5)


def test_partials_that_run_on_from_the_end_of_a_c_plus_p_line_are_lines_of_their_own():
    node = [50.0, 50.0, 50.0]
    whole = line(1, [10, 50, 50], node, P1 + WHOLE_C, kind='c+p')
    one = line(2, node, [62, 56, 50], P1 + HALF_C, kind='c/2+p')                       # 13 A, all of it within 4.5 a of
    other = line(3, node, [62, 44, 50], HALF_C, kind='c/2')                            # the end of the c+p line
    net = build_network([whole, one, other], A, C)
    assert not any('resolved_of' in l for l in net['lines'])
    junction, = net['nodes']
    assert sorted(junction['lines']) == [0, 1, 2] and junction['residual_type'] == '0'
    assert set(net['length']) == {'c+p', 'c/2+p', 'c/2'}
    # beside the line, not beyond its end: its detail, as before
    beside = line(2, [15, 55, 50], [45, 55, 50], P1 + HALF_C, kind='c/2+p')
    assert 'resolved_of' in build_network([whole, beside], A, C)['lines'][1]


def _apex(gap, rise):
    """Two p lines meet at a node that lacks -P3; a c+P3 line ends `gap` short of it; `rise` above, a node lacks -c."""
    low, high = [50.0, 50.0, 50.0], [50.0, 50.0, 50.0 + rise]
    return [line(1, [10, 50, 50], low, P1), line(2, low, [90, 50, 50], -P2),
            dict(line(3, [50, 20, 50], [50, 50 - gap, 50], WHOLE_C + P3, kind='c+p'), scan_axis=1),
            line(4, [10, 50, 50 + rise], high, -HALF_C, kind='c/2'), line(5, high, [90, 50, 50 + rise], HALF_C, kind='c/2')]


def test_three_open_items_that_cancel_are_joined_and_far_nodes_get_the_line_between_them():
    net = build_network(_apex(gap=8.0, rise=18.0), A, C)                               # 2.5 a and 5.6 a
    assert all(n['residual_type'] == '0' for n in net['nodes']) and len(net['nodes']) == 2
    arm, = [l for l in net['lines'] if l['line_ids'] == [3]]
    assert arm['ends'][1] is not None and arm['inferred_length'] == pytest.approx(8.0, abs=0.2)
    link, = net['links']
    assert link['name'] == 'c' and link['length'] == pytest.approx(18.0, abs=0.1)
    assert net['inferred_length']['<0001>'] == pytest.approx(18.0, abs=0.1)
    # the third item out of reach: the free end is not joined on the strength of it
    net = build_network(_apex(gap=8.0, rise=30.0), A, C)
    arm, = [l for l in net['lines'] if l['line_ids'] == [3]]
    assert net['links'] == [] and arm['ends'] == [None, None]
    assert sorted(n['residual_type'] for n in net['nodes']) == ['c', 'p']


def _lens(span, with_stub=False):
    """Two p lines from one node to another, `span` apart; each node lacks an arm, and the two arms cancel."""
    t = np.linspace(0.0, 1.0, 40)
    up = np.column_stack([20 + span * t, 50 + 8 * np.sin(np.pi * t), np.full(40, 50.0)])
    down = np.column_stack([20 + span * t, 50 - 8 * np.sin(np.pi * t), np.full(40, 50.0)])
    lines = [dict(line(1, up[0], up[-1], P1), points=up.tolist()), dict(line(2, down[0], down[-1], -P2), points=down.tolist())]
    if with_stub:                                                                      # 6 A of the missing line
        lines.append(line(3, [20 + span / 2 - 3, 50, 50], [20 + span / 2 + 3, 50, 50], P2 - P1, kind='1/3<11-20>', n=12))
    return lines


def test_the_last_open_items_of_a_cluster_are_joined_further_when_they_add_up_to_nothing():
    net = build_network(_lens(30.0), A, C)                                             # 9.3 a: beyond the usual reach
    link, = net['links']
    assert link['name'] == 'a' and link['length'] == pytest.approx(30.0, abs=0.1)
    assert all(n['residual_type'] == '0' for n in net['nodes'])
    assert len(build_network(_lens(36.0), A, C)['links']) == 1                         # 11.1 a (full set: the reach is 12 a)
    assert build_network(_lens(42.0), A, C)['links'] == []                             # 13 a: too far
    # with other items open in the cluster the usual reach holds: a junction 60 A away that lacks an arm
    far = [80.0, 110.0, 50.0]
    extra = [line(8, [50, 110, 50], far, P1), line(9, far, [110, 110, 50], -P2)]
    assert build_network(_lens(30.0) + extra, A, C)['links'] == []
    # a line that meets nothing at either end is closed in itself and does not hold the others open (full set)
    lone = line(9, [20, 110, 50], [60, 110, 50], P1)
    assert len(build_network(_lens(30.0) + [lone], A, C)['links']) == 1


def test_a_short_piece_of_the_missing_line_joins_where_its_vector_cancels():
    net = build_network(_lens(18.0, with_stub=True), A, C)
    piece, = [l for l in net['lines'] if l['line_ids'] == [3]]
    assert net['links'] == [] and None not in piece['ends'] and not piece.get('fragment')
    assert piece['length'] == pytest.approx(18.0, abs=0.3) and piece['inferred_length'] == pytest.approx(12.0, abs=0.3)
    assert all(n['residual_type'] == '0' for n in net['nodes'])
    # a short piece whose vector does not cancel what the nodes lack is left alone
    lines = _lens(18.0, with_stub=True)
    lines[2]['burgers_vector'] = P3.tolist()
    net = build_network(lines, A, C)
    piece, = [l for l in net['lines'] if l['line_ids'] == [3]]
    assert piece.get('fragment') and len(net['links']) == 1


def test_the_traced_paths_of_a_record_go_to_the_network_of_the_cluster_they_lie_in():
    node = [50.0, 50.0, 50.0]
    record = dict(structure='hcp', lat_param=A, lat_c=C, loops={},
                  hcp_partial_analysis=dict(branches=[line(1, [10, 50, 50], node, P1), line(2, node, [90, 50, 50], -P2)],
                                            traced_branches=[traced(0, node, [50, 90, 50], -P3, axis=1),
                                                             traced(1, [300, 300, 50], [340, 300, 50], P1)]))
    net = cascade_partial_networks(record)['1']
    # the far path joins nothing: it stays under its own cluster as a line by circuits alone (full set)
    assert len(net['lines']) == 4 and net['left_out'] == [] and net['traced_length'][BASAL_PARTIAL] == pytest.approx(80, abs=1.0)
    assert [l['line_ids'] for l in net['lines'] if l.get('unconnected')] == [['t1']]
    kept = dict(record, hcp_perfect_mode='dissociated', hcp_partial_lines=record['hcp_partial_analysis'])
    kept.pop('hcp_partial_analysis')
    assert len(cascade_partial_networks(kept)['1']['lines']) == 4
    # a cluster whose only paths are traced has its network too
    only = dict(record, hcp_partial_analysis=dict(branches=[], traced_branches=[dict(traced(0, [10, 50, 50], [50, 50, 50], P1), cluster_id=7)]))
    assert network_drawing_on(only) and list(cascade_partial_networks(only)) == ['7']


def test_a_ring_the_circuits_follow_all_the_way_round_is_a_line_without_ends():
    # HD-005, full set: the 2 nm c+a early in its minimisation is one closed c+a ring by circuits
    t = np.linspace(0.0, 2 * np.pi, 81)
    rng = np.random.default_rng(3)
    ring = np.column_stack([30 + 10 * np.cos(t), 30 + 10 * np.sin(t), 20 + 0.0 * t]) + rng.normal(0, 0.3, (81, 3))
    ring[-1] = ring[0]
    b = np.array([A, 0.0, C])
    whole = dict(points=ring.tolist(), burgers_vector=b.tolist(), burgers_type='1/3<11-23>', closed=True, scan_axis=1,
                 status='bond_circuit_measured', method='reciprocal_bond_circuits', line_id=0)
    net = build_network([whole], A, C)
    line, = net['lines']
    assert line['closed'] and net['free_ends'] == 0 and not net['nodes']
    assert np.allclose(line['points'][0], line['points'][-1])
    assert line['length'] == pytest.approx(2 * np.pi * 10, rel=0.06)           # the zigzag is fitted away
    # an open line of the same vector that leaves the ring's neighbourhood stays a line with two ends
    spur = line0 = dict(points=np.column_stack([np.linspace(60, 90, 30), np.full(30, 30.0), np.full(30, 20.0)]).tolist(),
                        burgers_vector=b.tolist(), burgers_type='1/3<11-23>', closed=False, scan_axis=0,
                        status='bond_circuit_measured', method='reciprocal_bond_circuits', line_id=1)
    net = build_network([whole, spur], A, C)
    assert sorted(bool(ln.get('closed')) for ln in net['lines']) == [False, True] and net['free_ends'] == 2


def network_drawing_on(record):
    import os
    before = os.environ.get('SAVI_HCP_PARTIAL_DRAW')
    os.environ['SAVI_HCP_PARTIAL_DRAW'] = 'network'
    try:
        return network_drawing(record)
    finally:
        if before is None:
            del os.environ['SAVI_HCP_PARTIAL_DRAW']
        else:
            os.environ['SAVI_HCP_PARTIAL_DRAW'] = before


def test_an_end_that_meets_nothing_keeps_the_reason_its_path_stopped(monkeypatch):
    # full set: every free end of a circuit line on the 3 nm c+a stops at atoms the tracer cannot read
    from savi.cascade_to_json import _hcp_network_lines
    node = [50.0, 50.0, 50.0]
    one = dict(line(1, [10, 50, 50], node, P1), method='reciprocal_bond_circuits', end_causes=['unread atoms', 'junction'])
    two = dict(line(2, node, [90, 50, 50], -P2), method='reciprocal_bond_circuits', end_causes=['junction', 'mesh edge'])
    track = dict(line(3, [10, 90, 50], [60, 90, 50], P1), status='field_measured')
    net = build_network([one, two, track], A, C)
    causes = sorted(str(c) for l in net['lines'] for c in l['end_causes'])
    assert causes == ['None', 'None', 'field scan ends', 'field scan ends', 'mesh edge', 'unread atoms']
    assert net['free_end_causes'] == {'unread atoms': 1, 'mesh edge': 1, 'field scan ends': 2} and net['free_ends'] == 4
    # a path turned to the sense of its scan axis keeps each cause at its own end
    back = dict(line(1, node, [10, 50, 50], P1), method='reciprocal_bond_circuits', end_causes=['junction', 'unread atoms'])
    flipped = build_network([back, two], A, C)
    assert flipped['free_end_causes'] == {'unread atoms': 1, 'mesh edge': 1}
    monkeypatch.setenv('SAVI_HCP_PARTIAL_DRAW', 'network')
    record = dict(structure='hcp', lat_param=A, lat_c=C, loops={}, hcp_partial_analysis=dict(branches=[one, two, track]))
    texts = sorted(e for l in _hcp_network_lines(record) for e in l['network']['ends_join'] if e.startswith('free end'))
    assert texts == ['free end at atoms the circuits cannot read (a core or a disordered patch)',
                     'free end at the edge of the atom window', 'free end where the field scan ends',
                     'free end where the field scan ends']


def _contour(kind, centre, radius, **more):
    ring = _ring(centre, radius)
    return dict(dict(clusterId='1', loopIndex=0, burgersType=kind, points=ring.tolist(),
                     length=float(np.linalg.norm(np.diff(ring, axis=0), axis=1).sum()), collective=dict(verdict='collective')), **more)


def test_without_a_parent_the_lines_are_compared_with_the_c_content_of_the_contours(monkeypatch):
    # full set: the 3 nm c+a thermal states and the 2 nm ellipse have no c or c+a contour for the share rule
    from savi.cascade_to_json import _hcp_contour_content, hcp_partial_networks_for_export
    monkeypatch.setenv('SAVI_HCP_PARTIAL_DRAW', 'network')
    record = dict(structure='hcp', lat_param=A, lat_c=C, loops={}, hcp_partial_analysis=dict(branches=_three()))
    # the lines carry (45 + 40) / 2 = 42.5 A of c content
    small = [_contour('1/6<20-23>', [50, 50], 8.0)]                 # c/2+p, rim 50 A: 25 A of c content
    large = [_contour('1/6<20-23>', [50, 50], 30.0)]                # rim 188 A: 94 A of c content
    assert _hcp_contour_content(small) == {'c/2+p': pytest.approx(50.2, abs=0.5)}
    net, = hcp_partial_networks_for_export(record, small)
    assert net['replaces_contours'] and net['c_content'] == pytest.approx(25.1, abs=0.3) and net['c_share'] > 1.5
    net, = hcp_partial_networks_for_export(record, large)
    assert not net['replaces_contours'] and net['c_share'] == pytest.approx(0.45, abs=0.02)
    assert '45% of the c content of the contours here' in net['counts']
    # contours without c content: the lines are the report where they hold some
    net, = hcp_partial_networks_for_export(record, [_contour('1/3<11-20>', [50, 50], 8.0)])
    assert net['replaces_contours'] and net['contours_hold'] == {'a': pytest.approx(50.2, abs=0.5)}
    # lines without c content beside a contour that is counted: the contour stays the report
    basal = dict(record, hcp_partial_analysis=dict(branches=[line(1, [10, 50, 50], [70, 50, 50], P1)]))
    net, = hcp_partial_networks_for_export(basal, [_contour('1/3<10-10>', [50, 50], 8.0)])
    assert not net['replaces_contours'] and 'neither the lines nor the contours' in net['counts']
    # and with no counted contour they are what partial mode reports
    net, = hcp_partial_networks_for_export(basal, [_contour('1/3<10-10>', [50, 50], 8.0, smallUnread=True)])
    assert net['replaces_contours'] and net['lines'][0]['counted']
    # contours that the statistics do not count hold nothing
    assert _hcp_contour_content([_contour('1/6<20-23>', [50, 50], 8.0, isChild=True),
                                 _contour('<0001>', [50, 50], 8.0, collective=dict(verdict='not collective'))]) == {}


def test_a_whole_a_line_along_an_a_loop_is_that_loops_rim_and_is_counted_once(monkeypatch):
    # full set, 3 nm c+a at 5 ps: the circuits follow 31 A of the rim of an a loop the contour gives as 43 A
    from savi.cascade_to_json import hcp_partial_networks_for_export
    monkeypatch.setenv('SAVI_HCP_PARTIAL_DRAW', 'network')
    ring = _ring([150, 150], 8.0)
    arc = ring[2:30] + [0.0, 0.0, 1.5]                               # along the rim, 1.5 A off it
    a_line = dict(points=arc.tolist(), burgers_vector=(P1 - P2).tolist(), burgers_type='1/3<11-20>', closed=False,
                  scan_axis=0, status='bond_circuit_measured', method='reciprocal_bond_circuits', line_id=0, cluster_id=1)
    assert beside_contour(arc, ring, A) == pytest.approx(1.0) and beside_contour(arc + [0, 0, 12.0], ring, A) == 0.0
    record = dict(structure='hcp', lat_param=A, lat_c=C, loops={},
                  hcp_partial_analysis=dict(branches=_three() + [dict(a_line, line_id=4)]))
    # the lines of the cluster are its report (they hold c content, the a loop holds none); the a loop stays counted
    net, = hcp_partial_networks_for_export(record, [_contour('1/3<11-20>', [150, 150], 8.0)])
    whole, = [l for l in net['lines'] if l['burgers_type'] == '1/3<11-20>']
    assert net['replaces_contours'] and not whole['counted'] and 'rim of the a loop' in whole['not_counted']
    assert sorted(net['counted_length']) == ['1/3<10-10>', 'c/2', 'c/2+p']
    # away from any a loop the a line is a line of the count, in perfect-dissociated too
    net, = hcp_partial_networks_for_export(record, [])
    whole, = [l for l in net['lines'] if l['burgers_type'] == '1/3<11-20>']
    assert whole['counted']
    kept = dict(record, hcp_perfect_mode='dissociated', hcp_partial_lines=record['hcp_partial_analysis'])
    kept.pop('hcp_partial_analysis')
    net, = hcp_partial_networks_for_export(kept, [])
    assert sorted(net['counted_length']) == ['1/3<11-20>', 'c/2', 'c/2+p']


def test_the_circuit_tracer_follows_the_pair_closures_only_with_the_switch(monkeypatch):
    import savi.hcp_bond_partials as bond
    monkeypatch.delenv('SAVI_HCP_PARTIAL_DRAW', raising=False)
    assert (0, 36) not in bond._families() and (3, 36) not in bond._families()
    monkeypatch.setenv('SAVI_HCP_PARTIAL_DRAW', 'network')
    families = bond._families()
    assert families[0, 36] == ('a', '1/3<11-20>') and families[3, 36][1] == 'c/2+a' and families[3, 48][1] == 'c/2+2p'


def test_a_field_track_beside_the_circuit_line_it_is_a_partial_of_is_that_lines_detail():
    # full set: a 5 nm c loop is one c line by circuits and two c/2 tracks of the field on the two layers of its rim
    whole = dict(line(1, [10, 50, 50], [90, 50, 50], [0, 0, C], kind='<0001>'), method='reciprocal_bond_circuits')
    upper = field(2, [20, 50, 52.6], [80, 50, 52.6], HALF_C, 'c/2')
    lower = field(3, [20, 50, 47.4], [80, 50, 47.4], HALF_C, 'c/2')
    net = build_network([whole, upper, lower], A, C)
    by = {l['line_ids'][0]: l for l in net['lines']}
    assert by[2]['resolved_of'] == by[1]['index'] and by[3]['resolved_of'] == by[1]['index']
    assert net['length'] == {'<0001>': pytest.approx(80.0, abs=0.5)} and sum(net['resolved_length'].values()) == pytest.approx(120.0, abs=2.0)
    # two c/2 lines both by circuits are two lines (the circuits resolved them), and a c/2 track far off is its own line
    apart = dict(line(2, [20, 50, 52.6], [80, 50, 52.6], HALF_C, kind='c/2'), method='reciprocal_bond_circuits')
    assert 'resolved_of' not in {l['line_ids'][0]: l for l in build_network([whole, apart], A, C)['lines']}[2]
    off = field(2, [20, 50 + 6 * A, 50], [80, 50 + 6 * A, 50], HALF_C, 'c/2')
    assert 'resolved_of' not in {l['line_ids'][0]: l for l in build_network([whole, off], A, C)['lines']}[2]
    # p tracks beside a whole a line by circuits: the same
    a_line = dict(line(1, [10, 50, 50], [90, 50, 50], P1 - P2, kind='1/3<11-20>'), method='reciprocal_bond_circuits')
    net = build_network([a_line, field(2, [20, 53, 50], [80, 53, 50], P1, BASAL_PARTIAL)], A, C)
    assert net['length'] == {'1/3<11-20>': pytest.approx(80.0, abs=0.5)}


def _arc_line(i, centre, radius, t0, t1, b, kind, z=50.0, n=60, **more):
    t = np.linspace(t0, t1, n)
    pts = np.column_stack([centre[0] + radius * np.cos(t), centre[1] + radius * np.sin(t), np.full(n, z)])
    return dict(line_id=i, burgers_type=kind, burgers_vector=list(map(float, b)), points=pts.tolist(), scan_axis=None,
                status='bond_circuit_measured', closed=False, cluster_id=1, **more)


def test_a_line_whose_own_ends_stand_a_gap_apart_is_a_ring():
    # full set: the 5 nm c loop after the minimisation is one c line by circuits whose two ends stop 5 A apart
    ring = _arc_line(1, [50, 50], 20.0, 0.2, 2 * np.pi - 0.2, [0, 0, C], '<0001>')       # ends 7.9 A apart, 118 A long
    net = build_network([ring], A, C)
    only, = net['lines']
    assert net['free_ends'] == 0 and only['ends'] == [0, 0] and net['nodes'][0]['kind'] == 'bridged'
    assert net['nodes'][0]['residual_type'] == '0' and only['length'] == pytest.approx(2 * np.pi * 20.0, rel=0.03)
    assert 6.0 < only['inferred_length'] < 10.0                                          # the gap, stated apart
    # a horseshoe (ends further apart than a gap) and an arc under three times its gap stay open
    assert build_network([_arc_line(1, [50, 50], 20.0, 0.0, np.pi, [0, 0, C], '<0001>')], A, C)['free_ends'] == 2
    assert build_network([_arc_line(1, [50, 50], 4.0, 0.9, 2 * np.pi - 0.9, [0, 0, C], '<0001>')], A, C)['free_ends'] == 2


def test_a_field_track_beside_the_gap_between_two_pieces_of_its_line_measures_the_line_across_it():
    # full set: the 5 nm c loop ten steps into the minimisation: c by circuits over 112 A of its rim in two pieces,
    # 22 A apart at both gaps (beyond the reach), and the two c/2 rings of the field all the way round
    def loop(with_field, r=25.0):
        pieces = [_arc_line(1, [50, 50], r, 0.5, 3.0, [0, 0, C], '<0001>'), _arc_line(2, [50, 50], r, 3.9, 5.9, [0, 0, C], '<0001>')]
        rings = [dict(_arc_line(3 + m, [50, 50], r, 0.0, 2 * np.pi, HALF_C, 'c/2', z=50.0 + dz, n=120), status='phase_measured')
                 for m, dz in enumerate((11.0, -11.0))]
        return build_network(pieces + (rings if with_field else []), A, C)
    assert loop(False)['free_ends'] == 4                                                 # nothing measures the gaps
    net = loop(True)
    assert net['free_ends'] == 0 and all(n['residual_type'] == '0' and n['kind'] == 'bridged' for n in net['nodes'])
    assert net['length'] == {'<0001>': pytest.approx(2 * np.pi * 25.0, rel=0.04)}        # the c line once, all round
    assert sum('resolved_of' in l for l in net['lines']) == 2 and len(net['nodes']) == 2
    assert 38.0 < sum(net['inferred_length'].values()) < 48.0                            # the two gaps, stated apart


def _split(second, node_gap=14.0):
    """A c line that runs as two c/2 lines between two junctions `node_gap` apart; one c/2 is measured from junction
    to junction, the other is `second` (a field track standing off) or nothing."""
    x0, x1 = 50.0 - node_gap / 2, 50.0 + node_gap / 2
    t = np.linspace(0.0, 1.0, 30)
    up = np.column_stack([x0 + node_gap * t, 50 + 6 * np.sin(np.pi * t), np.full(30, 50.0)])
    lines = [line(1, [10, 50, 50], [x0, 50, 50], [0, 0, C], kind='<0001>'), line(2, [x1, 50, 50], [90, 50, 50], [0, 0, C], kind='<0001>'),
             dict(line(3, up[0], up[-1], HALF_C, kind='c/2'), points=up.tolist())]
    return build_network(lines + ([second] if second is not None else []), A, C)


def test_a_measured_line_closes_two_junctions_before_a_line_that_nothing_measures():
    # full set, 5 nm c at 3 ps: the second c/2 of a split stretch is a field track 4.4 a from both junctions
    assert [(k['name'], round(k['length'])) for k in _split(None)['links']] == [('c/2', 14)]
    net = _split(field(4, [44, 35, 50], [56, 35, 50], HALF_C, 'c/2'))                    # 12 A long, 15 A from each junction
    assert net['links'] == [] and net['free_ends'] == 2 and all(n['residual_type'] == '0' for n in net['nodes'])
    second, = [l for l in net['lines'] if l['line_ids'] == [4]]
    assert second['ends'] == [0, 1] or second['ends'] == [1, 0]
    # a stub is no such line: the junctions keep the line they require and the stub stays a fragment
    net = _split(field(4, [47, 35, 50], [53, 35, 50], HALF_C, 'c/2', n=10))
    assert [k['name'] for k in net['links']] == ['c/2'] and [l['line_ids'] for l in net['lines'] if l.get('fragment')] == [[4]]


def test_a_field_track_is_taken_beside_all_the_pieces_of_its_circuit_line_together():
    # full set, 5 nm c vacancies at step 50: the c ring by circuits is in four pieces, the c/2 rings of the field too
    pieces = [dict(line(1, [0, 50, 50], [38, 50, 50], [0, 0, C], kind='<0001>'), method='reciprocal_bond_circuits'),
              dict(line(2, [50, 50, 50], [88, 50, 50], [0, 0, C], kind='<0001>'), method='reciprocal_bond_circuits')]
    track = field(3, [22, 50, 60], [66, 50, 60], HALF_C, 'c/2')                # over the 12 A gap between the pieces
    by = {l['line_ids'][0]: l for l in build_network(pieces + [track], A, C)['lines']}
    assert 'resolved_of' in by[3]
    # beside one piece alone it runs on past the end of that piece: not its detail
    assert 'resolved_of' not in {l['line_ids'][0]: l for l in build_network(pieces[:1] + [track], A, C)['lines']}[3]
    # the pieces of a c+p line are judged one by one, as before: its partials are lines by circuits in their own right
    cp = P1 + [0, 0, C]
    pieces = [dict(line(1, [0, 50, 50], [38, 50, 50], cp, kind='c+p'), method='reciprocal_bond_circuits'),
              dict(line(2, [69, 50, 50], [107, 50, 50], cp, kind='c+p'), method='reciprocal_bond_circuits')]
    part = line(3, [10, 56, 50], [97, 56, 50], P1 + HALF_C, kind='c/2+p')
    assert 'resolved_of' not in {l['line_ids'][0]: l for l in build_network(pieces + [part], A, C)['lines']}[3]


def _closed_pair(span, short=0.0):
    """Two c/2+p lines from one junction to another (a loop of one vector); `short` cuts that much off every end."""
    t = np.linspace(short / span, 1.0 - short / span, 40)
    up = np.column_stack([20 + span * t, 50 + 9 * np.sin(np.pi * t), np.full(40, 50.0)])
    down = np.column_stack([20 + span * t, 50 - 9 * np.sin(np.pi * t), np.full(40, 50.0)])
    b = P1 + HALF_C
    return [dict(line(1, up[0], up[-1], b, kind='c/2+p'), points=up.tolist()),
            dict(line(2, down[0], down[-1], -b, kind='c/2+p'), points=down.tolist())]


def test_a_network_closed_by_measurement_is_the_report_whatever_the_contours_add_up_to(monkeypatch):
    # full set: the 3 nm c loop after the transformation has the same closed network in every state (c/2+p and c/2
    # over 120 A, eight junctions that conserve) while its contours give 100 to 233 A of c/2+p from state to state
    from savi.cascade_to_json import hcp_partial_networks_for_export
    monkeypatch.setenv('SAVI_HCP_PARTIAL_DRAW', 'network')
    big = [dict(_contour('1/6<20-23>', [35, 50], 30.0))]             # 188 A of c/2+p: 94 A of c content
    record = dict(structure='hcp', lat_param=A, lat_c=C, loops={}, hcp_partial_analysis=dict(branches=_closed_pair(30.0)))
    net, = hcp_partial_networks_for_export(record, big)
    assert net['free_ends'] == 0 and net['c_share'] < 0.5            # the share rule alone would keep the contours
    assert net['closed_by_measurement'] and net['replaces_contours'] and net['report_by_closure']
    assert 'close on one another at every end' in net['counts'] and all(l['counted'] for l in net['lines'])
    # a free end in the cluster: the lines are not complete, the share rule decides as before
    more = dict(record, hcp_partial_analysis=dict(branches=_closed_pair(30.0) + [line(3, [20, 80, 50], [60, 80, 50], P1)]))
    net, = hcp_partial_networks_for_export(more, big)
    assert not net['closed_by_measurement'] and not net['replaces_contours']
    # closed only by what was joined across gaps (over 40% of the length): the same
    gaps = dict(record, hcp_partial_analysis=dict(branches=_closed_pair(22.0, short=4.5)))
    net, = hcp_partial_networks_for_export(gaps, big)
    assert net['free_ends'] == 0 and net['measured_share'] < 0.6
    assert not net['closed_by_measurement'] and not net['replaces_contours']
    # lines without c content closed on one another are no report of a loop with c: the contours stay
    b = _closed_pair(30.0)
    for l in b:
        l['burgers_vector'] = [v for v in (np.array(l['burgers_vector']) * [1, 1, 0])]; l['burgers_type'] = BASAL_PARTIAL
    net, = hcp_partial_networks_for_export(dict(record, hcp_partial_analysis=dict(branches=b)), big)
    assert not net['closed_by_measurement'] and not net['replaces_contours']


def test_every_contour_with_c_content_in_a_cluster_whose_lines_are_the_report_is_an_outline(monkeypatch):
    # full set, 2 nm c ellipse in perfect-dissociated: two contours read without a family there (c/2+p in partial
    # mode) stayed counted beside the lines of their own cluster, 58 A of c/2+p twice
    from savi.cascade_to_json import _hcp_contour_content, extract_loops
    import savi.cascade_to_json as export
    monkeypatch.setenv('SAVI_HCP_PARTIAL_DRAW', 'network')
    half = dict(_contour('1/6<20-23>', [35, 50], 8.0), loopIndex=0)                   # of partial content
    numeric = dict(_contour('1/6<20-23> (numeric c/2+p)', [35, 50], 7.0), loopIndex=1)   # counted as c/2+p, not listed as partial
    a_loop = dict(_contour('1/3<11-20>', [150, 150], 8.0), loopIndex=2)               # no c content: stays counted
    assert _hcp_contour_content([numeric]) == {'c/2+p': pytest.approx(44.0, abs=0.5)} and not export._hcp_partial_contour(numeric)
    monkeypatch.setattr(export, '_extract_loops_base', lambda cascade: [dict(half), dict(numeric), dict(a_loop)])
    record = dict(structure='hcp', lat_param=A, lat_c=C, loops={}, hcp_partial_analysis=dict(branches=_closed_pair(30.0)))
    by = {lp['loopIndex']: lp for lp in extract_loops(record)}
    assert by[0].get('networkOutline') and by[1].get('networkOutline') and not by[2].get('networkOutline')


def test_a_parent_beside_other_contours_with_c_content_does_not_stand_for_the_whole_loop(monkeypatch):
    # full set, 3 nm c at the end of the fixed-box minimisation: a c contour of 70 A stands beside 188 A of c/2+p
    # contours in one cluster; perfect-dissociated reported the contours (c content 164 A) where its lines, closed
    # by measurement, carry 105 A, and partial mode reported the lines
    from savi.cascade_to_json import extract_loops, hcp_partial_networks_for_export
    import savi.cascade_to_json as export
    monkeypatch.setenv('SAVI_HCP_PARTIAL_DRAW', 'network')
    parent = dict(loop_index=0, burgers_type='<0001>', length=60.0, points=_ring([150, 150], 9.5).tolist(),
                  collective=dict(verdict='collective'))
    shown = dict(_contour('<0001>', [150, 150], 9.5), loopIndex=0)
    other = dict(_contour('1/6<20-23>', [35, 50], 12.0), loopIndex=1)
    record = dict(structure='hcp', lat_param=A, lat_c=C, loops={'1': [parent]}, hcp_perfect_mode='dissociated',
                  hcp_partial_lines=dict(branches=_closed_pair(30.0)))
    # the parent alone: it is the report, the lines its detail (as accepted on the 5 nm c+a)
    net, = hcp_partial_networks_for_export(record, [dict(shown)])
    assert not net['replaces_contours'] and not net['partly_dissociated'] and not any(l['counted'] for l in net['lines'])
    # beside another contour with c content: the lines are counted; the parent, with no line along it here, stays
    # counted as its own contour, and the other contour is an outline
    net, = hcp_partial_networks_for_export(record, [dict(shown), dict(other)])
    assert net['partly_dissociated'] and net['replaces_contours'] and all(l['counted'] for l in net['lines'])
    assert not net['parent_rims'] and '<0001>' not in net['counted_length']
    monkeypatch.setattr(export, '_extract_loops_base', lambda cascade: [dict(shown), dict(other)])
    by = {lp['loopIndex']: lp for lp in extract_loops(record)}
    assert not by[0].get('networkOutline') and by[1].get('networkOutline')
    # a contour without c content beside the parent changes nothing
    net, = hcp_partial_networks_for_export(record, [dict(shown), dict(_contour('1/3<11-20>', [35, 50], 12.0), loopIndex=1)])
    assert not net['partly_dissociated'] and not net['replaces_contours']


def test_strict_perfect_reports_the_lines_only_where_no_parent_is_named(monkeypatch):
    # full set, 5 nm c at three thermal states: the strict contours read c over 83 to 94 A of a rim the circuits
    # follow all the way round (155 to 159 A); no parent is named there. Strict perfect then reports what
    # perfect-dissociated does. Where a parent stands nothing of the lines is exported: the frame is as without them.
    from savi.cascade_to_json import extract_loops, hcp_partial_networks_for_export
    from savi.hcp_partial_network import counts_basal, keeps_lines, strict_reports_lines
    import savi.cascade_to_json as export
    lines = dict(branches=_closed_pair(30.0) + [line(3, [20, 50, 50], [50, 50, 50], P1)])
    strict = dict(structure='hcp', lat_param=A, lat_c=C, loops={}, hcp_perfect_mode='strict', hcp_partial_lines=lines)
    assert not keeps_lines(strict)                                   # without the switch a strict run keeps no line
    monkeypatch.setenv('SAVI_HCP_PARTIAL_DRAW', 'network')
    assert keeps_lines(strict) and keeps_lines(dict(strict, hcp_perfect_mode='dissociated'))
    assert strict_reports_lines(strict) and not counts_basal(strict)
    # a partial-mode record (its analysis in it) is partial mode whatever its sub-mode key says
    partial = dict(strict, hcp_partial_analysis=lines)
    assert not strict_reports_lines(partial) and counts_basal(partial)
    composite = dict(_contour('1/6<20-23>', [35, 50], 30.0))
    net, = hcp_partial_networks_for_export(strict, [dict(composite)])
    assert net['replaces_contours'] and net['strict_no_parent'] and net['counts'].startswith('no parent loop is named here')
    counted = {l['burgers_type'] for l in net['lines'] if l['counted']}
    assert counted == {'c/2+p'} and BASAL_PARTIAL not in net['counted_length']        # the basal line is a link
    same, = hcp_partial_networks_for_export(dict(strict, hcp_perfect_mode='dissociated'), [dict(composite)])
    assert same['counted_length'] == net['counted_length']
    monkeypatch.setattr(export, '_extract_loops_base', lambda cascade: [dict(composite)])
    assert extract_loops(strict)[0].get('networkOutline')
    # a parent stands: strict perfect reports it and exports nothing of the lines
    parent = dict(loop_index=0, burgers_type='<0001>', length=60.0, points=_ring([35, 50], 9.5).tolist(),
                  collective=dict(verdict='collective'))
    shown = dict(_contour('<0001>', [35, 50], 9.5), loopIndex=0)
    named = dict(strict, loops={'1': [parent]})
    assert hcp_partial_networks_for_export(named, [dict(shown)]) == []
    monkeypatch.setattr(export, '_extract_loops_base', lambda cascade: [dict(shown)])
    assert not extract_loops(named)[0].get('networkOutline')
    # perfect-dissociated keeps drawing them as detail of the parent
    detail, = hcp_partial_networks_for_export(dict(named, hcp_perfect_mode='dissociated'), [dict(shown)])
    assert not detail['replaces_contours'] and detail['lines']


def test_the_paths_of_a_loop_across_the_box_boundary_meet_through_it(monkeypatch):
    # full set, the a loops placed on a corner, an edge and a face of the periodic box: the field hands over the
    # pieces of one ring in different periodic images, and their ends, which meet through the boundary, were free
    from savi.hcp_partial_network import beside_contour, cascade_partial_networks, contour_in_image, one_image, parent_rim
    box = np.array([80.0, 90.0, 100.0])
    up, down = _closed_pair(30.0)
    moved = dict(down, points=(np.array(down['points']) + [box[0], -box[1], 0.0]).tolist())      # another image
    record = dict(structure='hcp', lat_param=A, lat_c=C, loops={}, hcp_partial_analysis=dict(branches=[up, moved]))
    apart = cascade_partial_networks(record)['1']
    assert apart['free_ends'] == 4                                   # without a box nothing says they are one loop
    net = cascade_partial_networks(dict(record, box=box.tolist()))['1']
    assert net['free_ends'] == 0 and all(n['residual_type'] == '0' for n in net['nodes'])
    whole = cascade_partial_networks(dict(record, box=box.tolist(), hcp_partial_analysis=dict(branches=[up, down])))['1']
    assert len(net['nodes']) == len(whole['nodes']) and len(net['lines']) == len(whole['lines'])
    assert [l['length'] for l in net['lines']] == pytest.approx([l['length'] for l in whole['lines']])
    assert all(np.allclose(l['points'], w['points']) for l, w in zip(net['lines'], whole['lines']))
    # paths already in one image are handed back as they are
    same = one_image([up, down], box)
    assert same[0] is up and same[1] is down
    # a contour stored wrapped into the box is compared with the lines as one unbroken ring in their image
    ring = _ring([2.0, 50.0], 12.0)                                   # crosses x = 0
    wrapped = ring % box
    assert np.allclose(contour_in_image(wrapped, ring[:3], box), ring, atol=1e-9)
    arc = ring[ring[:, 0] < -1.0]                                     # the stretch beyond the boundary
    assert len(arc) > 5 and np.all(np.diff(np.flatnonzero(ring[:, 0] < -1.0)) == 1)
    assert beside_contour(arc, wrapped, A) < 0.6 and beside_contour(arc, wrapped, A, box) == 1.0      # under the cover of 0.6
    one = dict(lines=[dict(burgers_vector=[0.0, 0.0, C], points=ring[:25].tolist(), inferred=[])], links=[])
    rim = parent_rim(wrapped, one, A, box)
    assert rim['rim_length'] == pytest.approx(float(np.linalg.norm(np.diff(ring, axis=0), axis=1).sum()), rel=1e-6)
    assert parent_rim(wrapped, one, A)['rim_length'] > 2 * rim['rim_length']     # the jumps through the box counted


def test_a_stretch_of_a_neighbouring_loops_line_seen_from_this_window_is_counted_once():
    # full set, a c loop 30 A from an a loop: each loop's atom window holds a stretch of the other's line, and the
    # stretch was a line of both clusters (c/2+p 90 A reported for a line of 71 A); two a loops 25 A apart hold
    # each other's lines whole. A path is a line of the cluster whose contour it lies nearest to.
    from savi.hcp_partial_network import cascade_partial_networks, refile_by_contour
    up, down = _closed_pair(30.0)
    t = np.linspace(0.3, 0.7, 20)
    seen = np.column_stack([20 + 30.0 * t, 50 + 9 * np.sin(np.pi * t) + 0.6, np.full(20, 50.0)])       # 0.6 A off `up`
    again = dict(line(7, seen[0], seen[-1], np.array(up['burgers_vector']), kind='c/2+p', cluster=2), points=seen.tolist())
    own = line(8, [20, 120, 50], [60, 120, 50], P1, cluster=2)                                         # cluster 2's own line
    lens = np.vstack([np.array(up['points']), np.array(down['points'])[::-1]])
    loops = {'1': [dict(points=lens.tolist())], '2': [dict(points=_ring([40, 120], 20.0).tolist())]}
    record = dict(structure='hcp', lat_param=A, lat_c=C, loops=loops, hcp_partial_analysis=dict(branches=[up, down, again, own]))
    nets = cascade_partial_networks(record)
    alone = cascade_partial_networks(dict(record, hcp_partial_analysis=dict(branches=[up, down])))['1']
    assert sum(l['length'] for l in nets['1']['lines']) == pytest.approx(sum(l['length'] for l in alone['lines']))
    assert [l['burgers_type'] for l in nets['2']['lines']] == [BASAL_PARTIAL] and nets['1']['free_ends'] == 0
    groups = refile_by_contour({'1': [up, down], '2': [again, own]}, loops, A)
    assert [b['line_id'] for b in groups['2']] == [8] and groups['1'][-1]['seen_from_window_of'] == '2'
    # the whole of a loop seen from the other window, as long as its own copy: still the nearer contour's
    twin = dict(up, line_id=9, cluster_id=2)
    groups = refile_by_contour({'1': [up, down], '2': [twin, own]}, loops, A)
    assert [b['line_id'] for b in groups['1']] == [1, 2, 9] and [b['line_id'] for b in groups['2']] == [8]
    # a path near no other contour, and the paths of a cluster without a contour, stay where they are
    groups = {'1': [up, down], '2': [own]}
    assert refile_by_contour(groups, loops, A) is groups
    assert refile_by_contour({'1': [up, down], '3': [again]}, loops, A)['3'][0] is again


def test_a_lone_half_prism_line_along_an_a_loop_is_a_faulted_stretch_of_its_rim(monkeypatch):
    # full set, a vacancy loops (five states): an edge stretch 1/2<10-10> of 9 to 11 A lies on the contour of the a
    # loop and joins nothing. a = 1/2<10-10> + 1/6<11-20>: the rim is faulted on its prism plane there.
    from savi.cascade_to_json import hcp_partial_networks_for_export
    monkeypatch.setenv('SAVI_HCP_PARTIAL_DRAW', 'network')
    ring = _ring([150, 150], 8.0)
    arc = ring[2:16] + [0.0, 0.0, 1.0]
    half = dict(field(1, arc[0], arc[-1], 1.5 * P1, '1/2<10-10>'), points=arc.tolist())
    record = dict(structure='hcp', lat_param=A, lat_c=C, loops={}, hcp_partial_analysis=dict(branches=[half]))
    net, = hcp_partial_networks_for_export(record, [_contour('1/3<11-20>', [150, 150], 8.0)])
    one, = net['lines']
    assert one['burgers_type'] == '1/2<10-10>' and one['ends'] == [None, None]
    assert one['on_rim'] and not one['counted'] and one['ends_join'] == ['on the rim of the a loop'] * 2
    assert 'faulted on its prism plane' in one['not_counted'] and not net['replaces_contours']
    # away from the contour, or beside a loop of another family, its ends stay free
    far = dict(half, points=(arc + [0.0, 0.0, 12.0]).tolist())
    net, = hcp_partial_networks_for_export(dict(record, hcp_partial_analysis=dict(branches=[far])), [_contour('1/3<11-20>', [150, 150], 8.0)])
    assert not net['lines'][0].get('on_rim') and all(e.startswith('free end') for e in net['lines'][0]['ends_join'])
    net, = hcp_partial_networks_for_export(record, [_contour('1/6<20-23>', [150, 150], 8.0)])
    assert not net['lines'][0].get('on_rim') and all(e.startswith('free end') for e in net['lines'][0]['ends_join'])
    # beside an a outline the statistics do not count (three states of the full set: a basal fault outline read a)
    net, = hcp_partial_networks_for_export(record, [_contour('1/3<11-20>', [150, 150], 8.0, smallUnread=True)])
    # there it is a field track with both ends free, which no circuit can confirm or join: drawn, not counted
    # (full set at the 20 a detour: 9 tracks of 11 to 18 A in 9 states)
    assert not net['lines'][0].get('on_rim') and not net['lines'][0]['counted']
    assert 'both ends free' in net['lines'][0]['not_counted'] and '1/2<10-10>' not in net['counted_length']
    # 50 keV cascade: two such lines that join only each other, in a cluster whose lines are the report
    second = dict(field(2, ring[16], ring[30], 1.5 * P2, '1/2<10-10>'), points=(ring[16:31] + [0.0, 0.0, 1.0]).tolist())
    first = dict(half, points=(ring[2:17] + [0.0, 0.0, 1.0]).tolist())
    both = dict(record, hcp_partial_analysis=dict(branches=_three() + [dict(first, line_id=7), dict(second, line_id=8)]))
    net, = hcp_partial_networks_for_export(both, [_contour('1/3<11-20>', [150, 150], 8.0)])
    halves = [l for l in net['lines'] if l['burgers_type'] == '1/2<10-10>']
    assert net['replaces_contours'] and len(halves) == 2 and any(e is not None for l in halves for e in l['ends'])
    assert all(l['on_rim'] and not l['counted'] for l in halves) and '1/2<10-10>' not in net['counted_length']


def test_an_a_contour_whose_rim_is_a_only_between_two_lines_with_c_is_counted_as_its_measured_a_line(monkeypatch):
    # 50 keV cascade: an a contour of 97 A, one a line of 37 A along it that ends on a c/2+p line at both ends;
    # circuits on the atoms read a at 8 of 24 points round the contour and a vector with c/2 at 12
    from savi.cascade_to_json import extract_loops, hcp_partial_networks_for_export
    monkeypatch.setenv('SAVI_HCP_PARTIAL_DRAW', 'network')
    half = np.array([0.0, 0.0, C / 2])
    b_a, b_in, b_out = P1 - P2, half + P1, half + P2               # b_in = b_a + b_out at each junction
    arc = lambda i, t0, t1, b, kind: _arc_line(i, [150, 150], 16.0, t0, t1, b, kind, z=51.0)
    lines = [arc(1, 0.0, 1.2, b_a, '1/3<11-20>'),                  # 19 A of a rim of 100 A
             dict(line(2, [150 + 16.0, 150, 51.0], [150 + 60.0, 150, 51.0], b_in, 'c/2+p'), scan_axis=None),
             dict(line(3, [150 + 16.0 * np.cos(1.2), 150 + 16.0 * np.sin(1.2), 51.0], [150 + 60.0 * np.cos(1.2), 150 + 60.0 * np.sin(1.2), 51.0],
                       b_out, 'c/2+p'), scan_axis=None)]
    record = dict(structure='hcp', lat_param=A, lat_c=C, loops={}, hcp_partial_analysis=dict(branches=lines))
    contour = _contour('1/3<11-20>', [150, 150], 16.0)
    net, = hcp_partial_networks_for_export(record, [contour])
    whole, = [l for l in net['lines'] if l['burgers_type'] == '1/3<11-20>']
    assert net['replaces_contours'] and net['a_rims_as_lines'] == [0]
    assert whole['counted'] and whole['in_place_of_contour'] == 0 and whole['length'] < 0.6 * contour['length']
    assert net['counted_length']['1/3<11-20>'] == pytest.approx(whole['length'])
    # an a line that covers the rim, or one no line with c joins, leaves the loop the report (the test above)
    long = [arc(1, 0.0, 4.4, b_a, '1/3<11-20>'), lines[1],
            dict(line(3, [150 + 16.0 * np.cos(4.4), 150 + 16.0 * np.sin(4.4), 51.0], [150 + 60.0 * np.cos(4.4), 150 + 60.0 * np.sin(4.4), 51.0],
                      b_out, 'c/2+p'), scan_axis=None)]
    net, = hcp_partial_networks_for_export(dict(record, hcp_partial_analysis=dict(branches=long)), [contour])
    whole, = [l for l in net['lines'] if l['burgers_type'] == '1/3<11-20>']
    assert net['a_rims_as_lines'] == [] and not whole['counted'] and 'rim of the a loop' in whole['not_counted']


def test_a_small_a_contour_on_lines_with_c_and_no_a_line_along_it_is_an_outline(monkeypatch):
    # full set, 2 nm c at 3 ps: a contour of 4 atoms read a, 22 A, with c/2 lines along all of it and no a on the atoms
    from savi.cascade_to_json import hcp_partial_networks_for_export
    monkeypatch.setenv('SAVI_HCP_PARTIAL_DRAW', 'network')
    record = dict(structure='hcp', lat_param=A, lat_c=C, loops={}, hcp_partial_analysis=dict(branches=_three()))
    small = _contour('1/3<11-20>', [70, 50], 3.5, nSia=4)           # on the c/2+p line of _three
    net, = hcp_partial_networks_for_export(record, [small])
    assert net['replaces_contours'] and net['small_a_outlines'] == [0]
    # six atoms, or lines away from it: the contour stays counted
    net, = hcp_partial_networks_for_export(record, [dict(small, nSia=6)])
    assert net['small_a_outlines'] == []
    net, = hcp_partial_networks_for_export(record, [_contour('1/3<11-20>', [70, 90], 3.5, nSia=4)])
    assert net['small_a_outlines'] == []


def test_a_second_a_path_between_two_junctions_of_a_rim_is_the_rim_again(monkeypatch):
    # 50 keV cascade, cluster 182: the rim of an a loop traced over 80 A, and two a lines of 10 A between its junctions
    from savi.cascade_to_json import hcp_partial_networks_for_export
    monkeypatch.setenv('SAVI_HCP_PARTIAL_DRAW', 'network')
    a1, a2 = np.array([A, 0.0, 0.0]), np.array([A / 2, A * np.sqrt(3) / 2, 0.0])
    upper = _arc_line(11, [150, 150], 20.0, 0.0, np.pi, a1, '1/3<11-20>')
    lower = _arc_line(12, [150, 150], 20.0, np.pi, 2 * np.pi, a2, '1/3<11-20>')
    chord = dict(line_id=13, burgers_type='1/3<11-20>', burgers_vector=list(a1 - a2), scan_axis=None, closed=False, cluster_id=1,
                 status='bond_circuit_measured', points=[[130.0 + 2 * k, 150.0, 50.0] for k in range(21)])
    record = dict(structure='hcp', lat_param=A, lat_c=C, loops={},
                  hcp_partial_analysis=dict(branches=_three() + [upper, lower, chord]))
    net, = hcp_partial_networks_for_export(record, [_contour('1/3<11-20>', [150, 150], 20.0)])
    whole = [l for l in net['lines'] if l['burgers_type'] == '1/3<11-20>']
    assert len(whole) == 3 and not any(l['counted'] for l in whole)
    assert sum('second path' in l['not_counted'] for l in whole) == 1
    # without the loop beside them all three are lines of the count
    net, = hcp_partial_networks_for_export(record, [])
    assert all(l['counted'] for l in net['lines'] if l['burgers_type'] == '1/3<11-20>')


def test_a_short_path_that_turns_inside_its_junction_is_a_fragment_and_the_junction_conserves():
    # full set at the 20 a detour, 2 nm mixed c at 3 ps: a p path of 5.5 A stands on the junction of three p lines
    # and ends free 1.1 a from it; the three conserve without it
    node = [50.0, 50.0, 50.0]
    net = build_network(_three() + [line(4, node, [52.0, 53.0, 51.0], P2)], A, C)
    stub, = [l for l in net['lines'] if l['line_ids'] == [4]]
    assert stub.get('fragment') and stub['ends'] == [None, None]
    assert [n['residual_type'] for n in net['nodes']] == ['0'] and len(net['nodes'][0]['lines']) == 3
    # a path of three lattice spacings or more leaves the junction: it stays, and the junction names what is left
    net = build_network(_three() + [line(4, node, [58.0, 60.0, 51.0], P2)], A, C)
    long, = [l for l in net['lines'] if l['line_ids'] == [4]]
    assert not long.get('fragment') and long['ends'].count(None) == 1 and net['nodes'][0]['residual_type'] != '0'
