"""Sheet separation for HCP interstitial clusters (savi/hcp_sheets.py). Not yet called by the loop stage."""
import numpy as np
import pytest

from savi.hcp_sheets import HCP_SHEET_MIN_ATOMS, fit_plane, split_sheets

A, C = 3.232, 5.149   # Zr


def _sheet(normal, centre, rows=6, cols=6, spacing=A):
    """A flat triangular patch of rows x cols atoms on the plane through `centre` with the given normal."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    u = np.cross(n, [0.3, 0.5, 0.8]); u /= np.linalg.norm(u)
    v = np.cross(n, u)
    pts = [(i + 0.5 * (j % 2) - cols / 2) * spacing * u + (j - rows / 2) * spacing * np.sqrt(3) / 2 * v
           for j in range(rows) for i in range(cols)]
    return np.asarray(pts) + np.asarray(centre, float)


def _angle(n1, n2):
    return np.degrees(np.arccos(min(1.0, abs(float(np.dot(n1, n2))))))


def test_one_flat_sheet_stays_one_sheet():
    P = _sheet([0, 0, 1], [0, 0, 0])
    res = split_sheets(P, A, C)
    assert len(res['sheets']) == 1
    assert (res['labels'] == 0).all() and res['core'].all()
    assert _angle(res['sheets'][0]['normal'], [0, 0, 1]) < 0.5


def test_two_separate_tilted_sheets_are_two_sheets():
    n2 = np.array([0.0, np.sin(np.radians(58)), np.cos(np.radians(58))])
    P = np.vstack([_sheet([0, 0, 1], [0, 0, 0], rows=7, cols=7), _sheet(n2, [0, 0, 40.0])])
    res = split_sheets(P, A, C)
    assert len(res['sheets']) == 2
    assert len(res['sheets'][0]['indices']) == 49 and len(res['sheets'][1]['indices']) == 36   # largest first
    assert _angle(res['sheets'][0]['normal'], [0, 0, 1]) < 0.5
    assert _angle(res['sheets'][1]['normal'], n2) < 0.5
    assert (res['labels'] >= 0).all()


def _roof(half_angle_deg, cols):
    """Two flat facets that meet along the line x = 0, each tilted by half_angle_deg from the basal plane."""
    t = np.radians(half_angle_deg)
    left = _sheet([np.sin(t), 0, np.cos(t)], [0, 0, 0], rows=6, cols=cols)
    right = _sheet([-np.sin(t), 0, np.cos(t)], [0, 0, 0], rows=6, cols=cols)
    return np.vstack([left[left[:, 0] < -0.5 * A], right[right[:, 0] > 0.5 * A]])


def test_two_facets_joined_along_an_edge_are_two_sheets():
    """A roof: two facets of about 19 A width each, 60 degrees between them."""
    res = split_sheets(_roof(30, 12), A, C)
    assert len(res['sheets']) == 2
    assert all(abs(_angle(s['normal'], [0, 0, 1]) - 30) < 3 for s in res['sheets'])
    assert _angle(res['sheets'][0]['normal'], res['sheets'][1]['normal']) > 54
    assert (res['labels'] >= 0).mean() > 0.9


def test_a_shallow_narrow_roof_stays_one_sheet():
    """Limit of the rule: facets 15 degrees off the mean plane and under 10 A wide stay inside the core
    thickness of one plane (3c/8), so they are one sheet."""
    res = split_sheets(_roof(15, 6), A, C)
    assert len(res['sheets']) == 1


def test_a_single_row_of_atoms_is_no_sheet():
    P = np.array([[i * A, 0.0, 0.0] for i in range(20)])
    res = split_sheets(P, A, C)
    assert res['sheets'] == [] and (res['labels'] == -1).all()


def test_fewer_atoms_than_the_minimum_is_no_sheet():
    P = _sheet([0, 0, 1], [0, 0, 0], rows=2, cols=3)
    assert len(P) < HCP_SHEET_MIN_ATOMS
    res = split_sheets(P, A, C)
    assert res['sheets'] == [] and (res['labels'] == -1).all() and not res['core'].any()


def test_stray_atom_one_basal_step_off_is_adopted_not_core():
    P = np.vstack([_sheet([0, 0, 1], [0, 0, 0]), [[0.3 * A, 0.2 * A, 0.45 * C]]])
    res = split_sheets(P, A, C)
    assert len(res['sheets']) == 1
    assert res['labels'][-1] == 0 and not res['core'][-1]
    assert _angle(res['sheets'][0]['normal'], [0, 0, 1]) < 0.5      # the plane is fitted to the core atoms only


def test_far_atom_stays_unassigned():
    P = np.vstack([_sheet([0, 0, 1], [0, 0, 0]), [[0.0, 0.0, 3 * C]]])
    res = split_sheets(P, A, C)
    assert res['labels'][-1] == -1 and len(res['sheets']) == 1


def test_same_result_on_every_run_and_under_reordering():
    n2 = np.array([0.0, np.sin(np.radians(58)), np.cos(np.radians(58))])
    P = np.vstack([_sheet([0, 0, 1], [0, 0, 0], rows=7, cols=7), _sheet(n2, [0, 0, 40.0])])
    r1, r2 = split_sheets(P, A, C), split_sheets(P, A, C)
    assert (r1['labels'] == r2['labels']).all()
    perm = np.random.default_rng(0).permutation(len(P))
    r3 = split_sheets(P[perm], A, C)
    assert (r3['labels'] == r1['labels'][perm]).all()


def test_fit_plane_normal_points_up():
    c0, n, s = fit_plane(_sheet([0, 0, -1], [1, 2, 3]))
    assert n[2] > 0 and s[2] < 1e-6 and np.allclose(c0, [1, 2, 3], atol=A)


# ---- the loop-stage side: lines of different sheets are never joined (savi/interface.py) ----

def test_cut_between_groups_dense_and_sparse():
    from scipy.sparse import csr_matrix
    from savi.interface import _cut_between_groups
    full = np.ones((4, 4), dtype=bool)
    group = np.array([0, 0, 1, -1])
    want = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=bool)
    dense = _cut_between_groups(full, group)
    assert dense.dtype == full.dtype and (dense == want).all()
    sparse = _cut_between_groups(csr_matrix(full), group)
    assert (sparse.toarray() == want).all()


def _cascade_of(points):
    """A minimal record: one interstitial cluster '1' whose members are surviving interstitials."""
    coords = [[float(x), float(y), float(z), 1, 1, 1] for x, y, z in points]
    return dict(coords=coords, clusters={'1': list(range(len(coords)))}, cluster_sizes={'1': len(coords)},
                lat_param=A, lat_c=C, structure='hcp')


def _rows_as_lines(n_rows, cols, offset=0):
    return [dict(mainPoints=[(0, offset + r * cols + i) for i in range(cols)]) for r in range(n_rows)]


def test_one_sheet_cluster_is_left_alone():
    from savi.interface import _cluster_sheets
    P = _sheet([0, 0, 1], [0, 0, 0])
    assert _cluster_sheets(_cascade_of(P), '1', _rows_as_lines(6, 6)) is None


def test_lines_take_the_sheet_of_their_atoms():
    from savi.interface import _cluster_sheets, _sheet_record
    n2 = np.array([0.0, np.sin(np.radians(58)), np.cos(np.radians(58))])
    P = np.vstack([_sheet([0, 0, 1], [0, 0, 0], rows=7, cols=7), _sheet(n2, [0, 0, 40.0])])
    lines = _rows_as_lines(7, 7) + _rows_as_lines(6, 6, offset=49)
    info = _cluster_sheets(_cascade_of(P), '1', lines)
    assert info is not None and len(info['sheets']) == 2
    assert (info['group'][:7] == 0).all() and (info['group'][7:] == 1).all()
    rec = _sheet_record(info, range(7, 13))
    assert rec['index'] == 1 and rec['n_sheets'] == 2 and rec['n_atoms'] == 36 and rec['lines_in_sheet'] == 1.0
    assert _angle(np.array(rec['normal']), n2) < 0.5


def test_sheet_step_can_be_switched_off(monkeypatch):
    import savi.interface as itf
    n2 = np.array([0.0, np.sin(np.radians(58)), np.cos(np.radians(58))])
    P = np.vstack([_sheet([0, 0, 1], [0, 0, 0], rows=7, cols=7), _sheet(n2, [0, 0, 40.0])])
    monkeypatch.setattr(itf, 'HCP_SHEET_SPLIT', False)
    assert itf._cluster_sheets(_cascade_of(P), '1', _rows_as_lines(7, 7)) is None


# ---- parallel sheets stacked within one lattice step are one platelet

def test_parallel_sheets_one_step_apart_inside_each_other_are_one_sheet():
    """At temperature the survivors of one <a> loop spread over planes one step apart along the Burgers vector."""
    big = _sheet([1, 0, 0], [0, 0, 0], rows=12, cols=12)
    small = _sheet([1, 0, 0], [A, 0, 0], rows=5, cols=5)
    other = _sheet([1, 0, 0], [-A, 0, 0], rows=4, cols=4)
    res = split_sheets(np.vstack([big, small, other]), A, C)
    assert len(res['sheets']) == 1
    assert len(res['sheets'][0]['indices']) == 144 + 25 + 16
    assert _angle(res['sheets'][0]['normal'], [1, 0, 0]) < 0.5
    # the plane is that of the largest part
    assert abs(float(res['sheets'][0]['centre'][0])) < 0.2


def test_parallel_loops_further_apart_stay_two_sheets():
    """Two real loops on parallel planes 15 A apart (the pair constructions) must not be merged."""
    P = np.vstack([_sheet([1, 0, 0], [0, 0, 0], rows=8, cols=8), _sheet([1, 0, 0], [15.0, 0, 0], rows=7, cols=7)])
    res = split_sheets(P, A, C)
    assert len(res['sheets']) == 2


def test_parallel_sheets_side_by_side_stay_two_sheets():
    """One step apart but not over each other: two platelets, not one."""
    P = np.vstack([_sheet([1, 0, 0], [0, 0, 0], rows=7, cols=7), _sheet([1, 0, 0], [A, 0, 40.0], rows=6, cols=6)])
    res = split_sheets(P, A, C)
    assert len(res['sheets']) == 2


def test_stacked_merge_can_be_switched_off(monkeypatch):
    import savi.hcp_sheets as hs
    monkeypatch.setattr(hs, 'HCP_SHEET_STACK', False)
    P = np.vstack([_sheet([1, 0, 0], [0, 0, 0], rows=12, cols=12), _sheet([1, 0, 0], [A, 0, 0], rows=5, cols=5)])
    assert len(hs.split_sheets(P, A, C)['sheets']) == 2
