"""HD-003 and HD-005: how a loop read in one-layer pieces is reported (savi.hcp_rim.parent_rule).

'strict' (perfect mode, default; option A of HD-003, earlier name 'field'): the parent the pair fields and the bond
classes of the pieces agree on. 'dissociated' (perfect mode): the same parent, reported as its partial loops, one
per sheet. 'v25': the rule before HD-003, kept by partial mode. 'partials' (option B as built): the measured
partial loops; tube-wall pieces attached; the pieces' net reading as an annotation."""
import numpy as np
import pytest

from savi import hcp_layer_patches as hlp
from savi import hcp_rim


def _piece(label, n_sia, decisive=True, sheet=0, **extra):
    return dict(n_sia=n_sia, burgers_reading=dict(e1_parent=label, e1_decisive=decisive), sheet=dict(index=sheet), **extra)


def test_default_of_perfect_mode_is_strict(monkeypatch):
    monkeypatch.delenv('SAVI_HCP_PARENT', raising=False)
    assert hcp_rim.parent_rule() == 'strict'
    assert hcp_rim.parent_rule({}) == 'strict'
    assert hcp_rim.parent_rule(dict(hcp_dissociated_as='parent')) == 'strict'


def test_rule_follows_the_record_then_the_environment(monkeypatch):
    monkeypatch.delenv('SAVI_HCP_PARENT', raising=False)
    assert hcp_rim.parent_rule(dict(hcp_perfect_mode='dissociated')) == 'dissociated'
    assert hcp_rim.parent_rule(dict(hcp_dissociated_as='partials')) == 'v25'       # partial mode: not decided yet
    assert hcp_rim.names_field_parent(dict(hcp_perfect_mode='dissociated'))
    assert not hcp_rim.names_field_parent(dict(hcp_perfect_mode='v25'))
    with pytest.raises(ValueError):
        hcp_rim.parent_rule(dict(hcp_perfect_mode='loose'))
    monkeypatch.setenv('SAVI_HCP_PARENT', 'field')                                 # the earlier name of strict
    assert hcp_rim.parent_rule(dict(hcp_perfect_mode='dissociated')) == 'strict'
    monkeypatch.setenv('SAVI_HCP_PARENT', 'partials')
    assert hcp_rim.parent_rule() == 'partials' and not hcp_rim.names_field_parent()


def test_easy_keyword_sets_the_sub_mode():
    from savi.easy import _hcp_perfect_mode
    assert _hcp_perfect_mode(None, False) == 'strict'
    assert _hcp_perfect_mode('dissociated', False) == 'dissociated'
    assert _hcp_perfect_mode(None, True) == 'v25'
    with pytest.raises(ValueError):
        _hcp_perfect_mode('dissociated', True)          # a sub-mode of perfect mode only
    with pytest.raises(ValueError):
        _hcp_perfect_mode('partials', False)


def test_unknown_rule_is_refused(monkeypatch):
    monkeypatch.setenv('SAVI_HCP_PARENT', 'parent')
    with pytest.raises(ValueError):
        hcp_rim.parent_rule()


def test_field_majority_by_interstitials():
    # 3 nm c+a at the relaxed minimum: pieces of 86 and 8 interstitials read c, one of 9 reads c+a_5
    named = [(p, p['burgers_reading']['e1_parent']) for p in
             (_piece('<c>', 86), _piece('<c>', 8, sheet=3), _piece('<c+a>_5', 9, sheet=4))]
    assert hcp_rim._field_majority(named) == '<c>'


def test_field_majority_needs_two_thirds():
    named = [(p, p['burgers_reading']['e1_parent']) for p in (_piece('<c>', 50), _piece('<c+a>_5', 40, sheet=1))]
    assert hcp_rim._field_majority(named) is None


def _square(z, x0=0.0, side=20.0, n=8):
    t = np.linspace(0, 1, n, endpoint=False)
    edge = [(x0 + side * s, 0, z) for s in t] + [(x0 + side, side * s, z) for s in t] + \
           [(x0 + side * (1 - s), side, z) for s in t] + [(x0, side * (1 - s), z) for s in t]
    return np.array(edge, float).tolist()


def _cascade(sheets, walls, partial_of=None):
    group = []
    for i, (z, n) in enumerate(sheets):
        lp = dict(loop_index=i, points=_square(z), n_sia=n, loop_type='interstitial', burgers_type='1/6<20-23>',
                  layer_patch=dict(role='domains', sheet=dict(z=z, of=len(sheets))))
        if partial_of:
            lp['partial_of'] = dict(partial_of)
        group.append(lp)
    for j, (pts, n, btype) in enumerate(walls):
        lp = dict(loop_index=len(sheets) + j, points=pts, n_sia=n, loop_type='interstitial', burgers_type=btype,
                  composite=dict(segments=[]))
        if partial_of:
            lp['partial_of'] = dict(partial_of)
        group.append(lp)
    return dict(loops={8: group}, savi={8: dict(pieces_net=dict(parent='<c>', readings={'<c>': 94},
                                                                decisive_interstitials=94, pieces=2))})


def test_tube_wall_attached_in_option_b(monkeypatch):
    monkeypatch.setenv('SAVI_HCP_PARENT', 'partials')
    wall = [(10.0, 0.0, z) for z in np.linspace(41.0, 62.0, 8)]       # from the lower sheet to the upper one
    far = [(200.0, 0.0, z) for z in np.linspace(41.0, 62.0, 8)]       # a contour elsewhere in the cluster
    cascade = _cascade([(40.8, 35), (62.2, 28)], [(wall, 10, '||#'), (far, 9, '||#'), (wall, 60, '||#')])
    summary = {}
    hlp.attach_tube_walls(cascade, summary)
    group = cascade['loops'][8]
    assert group[2]['composite_child']['role'] == 'tube_wall'
    assert group[2]['composite_child']['parent_loop_index'] in (0, 1)
    assert 'composite_child' not in group[3]         # too far from either sheet
    assert 'composite_child' not in group[4]         # more atoms than a sheet: not a small piece
    assert all(lp['pieces_net']['parent'] == '<c>' for lp in group)
    assert [a['loop_index'] for a in summary['attached']] == [2]


def test_nothing_attached_under_the_v25_rule(monkeypatch):
    monkeypatch.delenv('SAVI_HCP_PARENT', raising=False)
    wall = [(10.0, 0.0, z) for z in np.linspace(41.0, 62.0, 8)]
    cascade = _cascade([(40.8, 35), (62.2, 28)], [(wall, 10, '||#')])
    cascade['hcp_dissociated_as'] = 'partials'           # partial mode keeps v25
    hlp.attach_tube_walls(cascade, {})
    assert not any(lp.get('composite_child') or lp.get('pieces_net') for lp in cascade['loops'][8])


def test_dissociated_sub_mode_attaches_pieces_of_the_parent(monkeypatch):
    monkeypatch.delenv('SAVI_HCP_PARENT', raising=False)
    wall = [(10.0, 0.0, z) for z in np.linspace(41.0, 62.0, 8)]
    parent = dict(parent='<c>', burgers_type='<0001>', population=163, length=102.2, pieces=4, whole=True)
    cascade = _cascade([(40.8, 35), (62.2, 28)], [(wall, 10, '||#')], partial_of=parent)
    cascade['hcp_perfect_mode'] = 'dissociated'
    hlp.attach_tube_walls(cascade, {})
    child = cascade['loops'][8][2]['composite_child']
    assert child['role'] == 'tube_wall' and child['rule'] == 'HD-003 P7 dissociated'


def test_option_a_attaches_pieces_of_the_parent(monkeypatch):
    monkeypatch.setenv('SAVI_HCP_PARENT', 'field')
    wall = [(10.0, 0.0, z) for z in np.linspace(41.0, 62.0, 8)]
    parent = dict(parent='<c>', burgers_type='<0001>', population=163, length=102.2, pieces=4)
    cascade = _cascade([(40.8, 35), (62.2, 28)], [(wall, 10, '||#')], partial_of=parent)
    hlp.attach_tube_walls(cascade, {})
    assert cascade['loops'][8][2]['composite_child']['role'] == 'tube_wall'


def test_whole_partials_follow_the_parent_record():
    # interface._dissociated_parent sets ``whole`` in the sub-modes of perfect mode; the v25 rule leaves it unset
    assert hlp._whole_partials(dict(partial_of=dict(parent='<c>', whole=True)))
    assert not hlp._whole_partials(dict(partial_of=dict(parent='<c>', whole=False)))
    assert not hlp._whole_partials(dict(partial_of=dict(parent='<c>')))
    assert not hlp._whole_partials({})


def test_dominant_half_step():
    parts = [dict(half_step='<20-23>_5', n=13), dict(half_step='<20-23>_2', n=12), dict(half_step='<20-23>_5', n=3)]
    name, counts = hlp._dominant(parts)
    assert name == '<20-23>_5' and counts == {'<20-23>_5': 16, '<20-23>_2': 12}


def test_pieces_net_reports_coverage_and_margin():
    pieces = [_piece('<c+a>_5', 11, sheet=4), _piece('<c+a>_1', 7, decisive=False, sheet=-1)]
    assert hcp_rim._field_majority([(pieces[0], '<c+a>_5')]) == '<c+a>_5'
    # one decisive piece: the annotation must say so (cascade_to_json), and pieces_net keeps the coverage
    import savi.hcp_rim as rim
    rim_counted = rim._counted
    try:
        rim._counted = lambda cascade, cid, lines_data, loops: pieces
        net = rim.pieces_net({}, 3, {}, pieces)
    finally:
        rim._counted = rim_counted
    assert net['pieces'] == 1 and net['counted_pieces'] == 2
    assert net['decisive_interstitials'] == 11 and net['counted_interstitials'] == 18
    assert net['runner_up'] is None and net['margin'] == 1.0


def _read(label, n_sia, e3, decisive=True, sheet=0):
    lp = _piece(label, n_sia, decisive=decisive, sheet=sheet, composite=True)
    lp['burgers_reading']['e3'] = dict(nearest_parent=e3) if e3 else None
    return lp


def _parent(pieces):
    named = [(p, p['burgers_reading']['e1_parent']) for p in pieces if p['burgers_reading']['e1_decisive']]
    return hcp_rim.field_parent(pieces, named)


def test_field_parent_3nm_minimum_reads_c():
    # 3 nm c+a at the relaxed minimum (Zr MA3): pair fields c 86 + 8, c+a_5 9; bond classes c, c+a_0, c+a_0
    fp = _parent([_read('<c>', 86, '<c>'), _read('<c>', 8, '<c+a>_0', sheet=3), _read('<c+a>_5', 9, '<c+a>_0', sheet=4)])
    assert fp['parent'] == '<c>' and fp['why'] == 'parent' and fp['bond_class_share'] == pytest.approx(86 / 94, abs=1e-3)


def test_field_parent_refuses_when_bond_classes_disagree():
    # 2 nm c+a ellipse at NVT 10000: pair fields c+a_0 on 67 and 12; bond classes of the 67 name c (the atoms read c)
    fp = _parent([_read('<c+a>_0', 67, '<c>'), _read('<c+a>_0', 12, '<c+a>_0', sheet=2)])
    assert fp['parent'] is None and fp['why'] == 'bond_classes_disagree' and fp['majority'] == '<c+a>_0'


def test_field_parent_needs_two_sheets_and_coverage():
    assert _parent([_read('<c>', 80, '<c>')])['why'] == 'one_sheet'
    fp = _parent([_read('<c>', 40, '<c>'), _read('<c>', 10, '<c>', sheet=1), _read('<c+a>_1', 30, None, decisive=False, sheet=2)])
    assert fp['why'] == 'coverage' and fp['parent'] is None
    # a piece without a bond-class estimate neither confirms nor contradicts
    fp = _parent([_read('<c>', 60, '<c>'), _read('<c>', 30, None, sheet=1)])
    assert fp['parent'] == '<c>' and fp['bond_class_share'] == 1.0
    assert _parent([_read('<c>', 60, None), _read('<c>', 30, None, sheet=1)])['why'] == 'no_bond_classes'


def test_pair_field_population_under_each_rule(monkeypatch):
    """The whole pair-field step: A takes the parent only where the bond classes agree; v25 needs unanimity."""
    from types import SimpleNamespace
    table = SimpleNamespace(parents={'<c>': [0, 0, 2.], '<c+a>_0': [1., 0, 2.], '<c+a>_5': [.5, -.87, 2.]},
                            indices={'<c>': (0, 0, 0, 1), '<c+a>_0': (2, -1, -1, 3), '<c+a>_5': (1, 1, -2, 3)},
                            burgers_type={'<c>': '<0001>', '<c+a>_0': '1/3<11-23>', '<c+a>_5': '1/3<11-23>'})
    cascade = dict(lat_param=1., lat_c=2., box=[80] * 3, cluster_sizes={8: 163})
    monkeypatch.setattr(hcp_rim, '_cut_volume', lambda *a, **k: dict(implied_atoms=160))
    monkeypatch.setattr(hcp_rim, '_adopted_atoms', lambda loops: 0)
    minimum = [_read('<c>', 86, '<c>'), _read('<c>', 8, '<c+a>_0', sheet=3), _read('<c+a>_5', 9, '<c+a>_0', sheet=4)]
    ellipse = [_read('<c+a>_0', 67, '<c>'), _read('<c+a>_0', 12, '<c+a>_0', sheet=2)]

    def run(loops):
        monkeypatch.setattr(hcp_rim, '_counted', lambda *a: loops)
        return hcp_rim.pair_field_population(cascade, 8, dict(lines=[]), loops, table)
    monkeypatch.delenv('SAVI_HCP_PARENT', raising=False)
    for mode in ('strict', 'dissociated'):                        # both sub-modes name the same parent
        cascade['hcp_perfect_mode'] = mode
        got = run(minimum)
        assert (got['variant'], got['basis'], got['pieces']) == ('<c>', 'pair_field_majority', 2), mode
        assert got['pair_share'] == pytest.approx(94 / 103)
        got = run(ellipse)                                        # no agreement: the v25 rule, E61 after
        assert (got['variant'], got['basis']) == ('<c+a>_0', 'pair_field'), mode
    cascade.pop('hcp_perfect_mode')
    monkeypatch.setenv('SAVI_HCP_PARENT', 'field')
    assert run(minimum)['basis'] == 'pair_field_majority'         # the earlier name of strict
    monkeypatch.setenv('SAVI_HCP_PARENT', 'v25')
    assert run(minimum) is None                                   # v25: the pieces do not all name one parent
    assert run(ellipse)['variant'] == '<c+a>_0'                  # v25 budgets it; E61 then decides (interface)


def test_option_a_keeps_v25_where_bond_classes_disagree(monkeypatch):
    """5 nm c+a at 100 to 300 K: unanimous c+a whose bond classes do not agree. A must not drop what v25 budgets."""
    from types import SimpleNamespace
    table = SimpleNamespace(parents={'<c>': [0, 0, 2.], '<c+a>_0': [1., 0, 2.]},
                            indices={'<c>': (0, 0, 0, 1), '<c+a>_0': (2, -1, -1, 3)},
                            burgers_type={'<c>': '<0001>', '<c+a>_0': '1/3<11-23>'})
    cascade = dict(lat_param=1., lat_c=2., box=[80] * 3, cluster_sizes={5: 427})
    monkeypatch.setattr(hcp_rim, '_cut_volume', lambda *a, **k: dict(implied_atoms=400))
    monkeypatch.setattr(hcp_rim, '_adopted_atoms', lambda loops: 0)
    loops = [_read('<c+a>_0', 150, '<c>'), _read('<c+a>_0', 120, '<c>', sheet=1), _read('<c+a>_0', 60, '<c+a>_0', sheet=2)]
    monkeypatch.setattr(hcp_rim, '_counted', lambda *a: loops)
    for rule in ('v25', 'field'):
        monkeypatch.setenv('SAVI_HCP_PARENT', rule)
        got = hcp_rim.pair_field_population(cascade, 5, dict(lines=[]), loops, table)
        assert (got['variant'], got['basis']) == ('<c+a>_0', 'pair_field'), rule


def test_stretched_outline_is_not_counted():
    """HD-005, owner 11 December: a c or c+a contour much longer than its interstitials can fill is not a loop."""
    from savi.hcp_collective import apply_stretched_outline
    def cascade(n, length, **extra):
        return dict(structure='hcp', lat_param=3.234, lat_c=5.168,
                    loops={1: [dict(dict(burgers_type='1/3<11-23>', n_sia=n, length=length, loop_type='interstitial'), **extra)]})
    stretched = cascade(7, 46.9)                 # Zr 3 nm c+a, NVT 3000: circle 18.4 A
    assert apply_stretched_outline(stretched) == 1
    loop = stretched['loops'][1][0]
    assert loop['small_unread']['reason'] == 'outline longer than its atoms can fill' and loop['is_significant'] is False
    assert apply_stretched_outline(stretched) == 0                       # idempotent
    assert apply_stretched_outline(cascade(12, 27.0)) == 0               # an ordinary small loop
    assert apply_stretched_outline(cascade(7, 46.9, loop_type='vacancy')) == 0
    assert apply_stretched_outline(cascade(7, 46.9, composite=dict(segments=[1]))) == 0
