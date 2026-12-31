"""Every HCP contour names a family (ledger rule P6), and a large relaxed loop is not dropped as too small."""
import numpy as np
import pytest

from savi.hcp_family_evidence import annotate_likely, likely_family, net_shift, report_sizes
from savi.interface import MIN_SIZE_FOR_LOOP, _component_size_for_loop, _hcp_loop_atoms, _keep_large_hcp

A, C = 3.2008, 5.2269


def composite(shift, halves=8, n=10, angle=None):
    reading = dict(kind='transformed', e3=dict(t_over_a=shift, b=[shift * A, 0.0, C], n=n, n_half_steps=halves))
    if angle is not None:
        reading['e1_angles'] = [('<c>', angle), ('<c+a>_1', 32.0 - angle)]
    return dict(burgers_type='||#', burgers_reading=reading)


@pytest.mark.parametrize('shift,label,percent', [(0.0, 'dissociated <c>', 100), (0.3, 'dissociated <c>', 70),
                                                 (0.7, 'dissociated <c+a>', 70), (1.0, 'dissociated <c+a>', 100)])
def test_net_shift_names_the_nearer_parent(shift, label, percent):
    out = likely_family(composite(shift))
    assert (out['label'], out['percent'], out['agree']) == (label, percent, True)


def test_two_measurements_are_averaged_and_compared():
    angle = float(np.degrees(np.arctan2(0.2 * A, C)))          # the pairs put the shift at 0.2 a
    loop = composite(0.6, angle=angle)
    assert net_shift(loop) == pytest.approx(dict(members=0.6, pairs=0.2), abs=1e-6)
    out = likely_family(loop)
    assert (out['family'], out['percent'], out['agree']) == ('c', 60, False)


def test_straight_members_are_not_called_dissociated():
    assert likely_family(composite(0.1, halves=2))['label'] == '<c>'


def test_one_layer_is_a_faulted_loop():
    loop = dict(burgers_type='||#', burgers_method='layer_patch_domains', parent_resultant=dict(members=54))
    out = likely_family(loop, half_share=0.68)
    assert (out['family'], out['percent'], out['readings']) == ('c/2+p', 68, 54)


def record(interstitials, vacancies, net):
    """One line per interstitial; each vacancy is attached to a line and counts against it."""
    rows = [[float(i), 0.0, 0.0, 1, 0, 1] for i in range(interstitials)]
    lines = [dict(mainPoints=[(0, i)], defectCount=1) for i in range(interstitials)]
    for ln in lines[:vacancies]:
        ln['defectCount'] = -1
    return dict(coords=rows, clusters={'7': list(range(interstitials))}, cluster_sizes={'7': net}), lines


def test_large_relaxed_loop_keeps_its_size():
    cascade, lines = record(330, 188, 144)
    assert _component_size_for_loop(lines, 'interstitial') < MIN_SIZE_FOR_LOOP
    assert _hcp_loop_atoms(lines, cascade, '7') == 144


def test_only_a_large_dropped_loop_is_kept():
    cascade, lines = record(330, 188, 144)
    cascade['structure'] = 'hcp'
    size = _component_size_for_loop(lines, 'interstitial')
    assert _keep_large_hcp(size, lines, cascade, '7', 'interstitial') == 144
    assert _keep_large_hcp(8, lines, cascade, '7', 'interstitial') == 8          # a size that keeps the loop is not touched
    assert _keep_large_hcp(size, lines, cascade, '7', 'vacancy') == size
    cascade, lines = record(4, 2, 4)                                             # four atoms beside a vacancy loop stay out
    cascade['structure'] = 'hcp'
    assert _keep_large_hcp(0, lines, cascade, '7', 'interstitial') == 0


def test_size_never_exceeds_the_atoms_present():
    cascade, lines = record(12, 0, 30)
    assert _hcp_loop_atoms(lines, cascade, '7') == 12
    cascade, lines = record(12, 0, -5)
    assert _hcp_loop_atoms(lines, cascade, '7') == 0


def test_sizes_are_reported_from_the_atoms_of_the_contour():
    cascade, _ = record(330, 188, 144)
    loop = dict(loop_type='interstitial', component_size=8, coord_indices=list(range(330)))
    cascade.update(structure='hcp', loops={'7': [loop]})
    report_sizes(cascade)
    assert loop['component_size'] == 144
    loop.update(coord_indices=list(range(20)), component_size=25)      # never lowered
    report_sizes(cascade)
    assert loop['component_size'] == 25


def test_a_record_without_clusters_is_left_alone():
    loop = dict(burgers_type='undetermined', burgers_annotation={})
    annotate_likely(dict(structure='hcp', lat_param=A, lat_c=C, box=[40, 40, 40], loops={'3': [loop]}))
    assert 'burgers_likely' not in loop


def test_the_family_and_percentage_are_exported():
    from savi.cascade_to_json import extract_loops
    loop = dict(composite(0.3), points=[[0, 0, 0], [5, 0, 0], [5, 5, 0], [0, 0, 0]], length=17.0, loop_type='interstitial')
    loop['burgers_likely'] = likely_family(loop)
    out = extract_loops(dict(loops={'7': [loop]}, structure='hcp'))
    assert (out[0]['burgersLikely']['label'], out[0]['burgersLikely']['percent']) == ('dissociated <c>', 70)
