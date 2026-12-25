"""HCP prismatic <a> vacancy platelets are read row by row, as the FCC ones are (venuFeat._hcp_vacancy_a_row_lines).

In HCP the atom between two empty sites of a basal row bows off the row towards the empty basal hollow, so the
angle at the atom is 115 to 135 degrees and not 150 to 180 as in FCC; an atom at the hollow can be read along
any of the three <11-20> and is put on its own row once the platelet's direction is known."""
import numpy as np
import pytest

from savi.venuFeat import _hcp_a_rows, _hcp_vacancy_a_row_lines, lineFeatsForCluster

A, C = 3.2340552785, 5.16765012726
CENTRE = np.array([40.0, 40.0, 40.0])
A1, A2 = A * np.array([1.0, 0, 0]), A * np.array([0.5, np.sqrt(3) / 2, 0])
HOLLOW = np.array([0.0, -A / (2 * np.sqrt(3)), 0.0])          # from a row's mid-point to the empty basal hollow


def lattice_sites(radius):
    """HCP sites near the centre, as (position, layer)."""
    out = []
    for k in range(-8, 9):
        for i in range(-12, 13):
            for j in range(-12, 13):
                p = i * A1 + j * A2 + k * np.array([0, 0, C / 2]) + (k % 2) * (A1 + A2) / 3
                if np.linalg.norm(p) <= radius:
                    out.append((p, k % 2))
    return out


def a_platelet(radius=10.0, bow=0.23, hollow_every=0, tilt=0.0):
    """Rows along x that each lack one atom, on a disc normal to x: per row the empty sites v V v and two atoms
    between them, bowed by `bow` spacings towards the hollow (every `hollow_every`-th row: at the hollow)."""
    rows, done = [], set()
    for p, layer in lattice_sites(radius + 3 * A):
        key = (round(p[1], 3), round(p[2], 3))
        if key in done or np.hypot(p[1], p[2]) > radius:
            continue
        done.add(key)
        x0 = round(-p[0] / A) * A + p[0] + tilt * p[1]            # the row's site nearest the disc
        x0 = p[0] - round((p[0] - tilt * p[1]) / A) * A
        site = np.array([x0, p[1], p[2]])
        side = HOLLOW * (1 if layer == 0 else -1)
        amount = 1.0 if hollow_every and len(done) % hollow_every == 0 else bow / (1 / (2 * np.sqrt(3)))
        rows.append([*(CENTRE + site), 0, 1, 1])
        for s in (-1, 1):
            rows.append([*(CENTRE + site + s * A1), 0, 1, 0])
            rows.append([*(CENTRE + site + s * A1 / 2 + amount * side), 1, 1, 0])
    return rows


def basal_fault_patch(radius=12.0, span=8):
    """One basal layer of empty sites with every atom at a hollow, three empty sites equally near: a faulted patch.
    A radius beyond the span gives a rhombus with its long diagonal along one <11-20>."""
    rows = []
    for i in range(-span, span + 1):
        for j in range(-span, span + 1):
            p = i * A1 + j * A2
            if np.linalg.norm(p) <= radius:
                rows.append([*(CENTRE + p), 0, 1, 1])
                rows.append([*(CENTRE + p + (A1 + A2) / 3), 1, 1, 0])
    return rows


def record(rows):
    n = len(rows)
    survivors = sum(1 for r in rows if r[3] == 0 and r[5] == 1)
    return dict(structure='hcp', lat_param=A, lat_c=C, lattice_params={'a': A, 'c': C}, box=[80.0] * 3,
                coords=[list(r) for r in rows], clusters={'1': list(range(n))}, cluster_sizes={'1': -survivors},
                eigen_features={'1': {'coords': [r[:3] for r in rows]}})


def test_three_close_packed_rows():
    units = _hcp_a_rows(record(a_platelet(6.0)))
    assert units is not None and units.shape == (3, 3)
    assert np.allclose(np.abs(units[:, 2]), 0, atol=1e-9)
    assert max(abs(float(u @ [1, 0, 0])) for u in units) > 0.999


def test_every_row_of_a_bowed_platelet_gives_one_line_along_the_burgers_vector():
    c = record(a_platelet(10.0))
    n_rows = sum(1 for r in c['coords'] if r[3] == 0 and r[5] == 1)
    lines, free = _hcp_vacancy_a_row_lines(c, '1', placed_before=0)
    assert lines is not None and len(lines) == n_rows and not free
    for ln in lines:
        assert abs(float(np.asarray(ln['eq'].t, float) @ [1, 0, 0])) > 0.999
        assert ln['defectCount'] == 1


def test_atoms_at_the_hollow_go_to_their_own_row():
    c = record(a_platelet(10.0, hollow_every=4))
    n_rows = sum(1 for r in c['coords'] if r[3] == 0 and r[5] == 1)
    lines, free = _hcp_vacancy_a_row_lines(c, '1', placed_before=0)
    assert lines is not None and len(lines) == n_rows
    assert all(abs(float(np.asarray(ln['eq'].t, float) @ [1, 0, 0])) > 0.999 for ln in lines)


def test_a_faulted_basal_patch_is_not_read_as_rows():
    lines, free = _hcp_vacancy_a_row_lines(record(basal_fault_patch()), '1', placed_before=0)
    assert lines is None and free is None


def _rows_alone(c):
    """Rows with their own atoms along each <11-20> read alone, and on the first reading by direction."""
    import savi.venuFeat as vf
    from collections import Counter
    units = vf._hcp_a_rows(c)
    read = lambda u: vf._build_vacancy_row_lines(c, '1', row_units=u, aligned_only=True,
                                                 straight_deg=vf.HCP_VACANCY_A_ROWS_STRAIGHT_DEG)[0]
    own = [ln for ln in read(units) if ln.get('row_atoms', 0) > 0]
    first = Counter(tuple(ln['forceAlign']['type4_canonical']) for ln in own)
    return sorted(first.values(), reverse=True), [sum(ln.get('row_atoms', 0) > 0 for ln in read(u[None, :])) for u in units]


def test_a_platelet_with_every_atom_at_the_hollow_is_read_along_its_rows():
    """At temperature, next to another loop, nearly every atom stands at the hollow, each takes one of the three
    <11-20> by chance and the first reading finds no direction. Each direction read alone shows it."""
    import savi.venuFeat as vf
    rng = np.random.default_rng(7)
    rows = a_platelet(10.0, hollow_every=1)
    for r in rows:
        if r[3] == 1:
            r[0] += rng.normal(0, 0.12)
            r[1] += rng.normal(0, 0.12)
    c = record(rows)
    n_rows = sum(1 for r in c['coords'] if r[3] == 0 and r[5] == 1)
    first, alone = _rows_alone(c)
    assert first[0] < vf.HCP_VACANCY_A_ROWS_SHARE * sum(first)                 # the first reading has no direction
    assert max(alone) == n_rows and sorted(alone)[1] < n_rows / vf.HCP_VACANCY_A_ROWS_LEAD
    lines, free = _hcp_vacancy_a_row_lines(c, '1', placed_before=0)
    assert lines is not None and len(lines) == n_rows and not free
    for ln in lines:
        assert abs(float(np.asarray(ln['eq'].t, float) @ [1, 0, 0])) > 0.999
        assert ln['defectCount'] == 1


def test_a_large_faulted_basal_patch_has_no_leading_direction():
    """Enough rows for the reading, but the same number along all three <11-20>: not a platelet of rows."""
    import savi.venuFeat as vf
    c = record(basal_fault_patch(radius=25.0, span=20))
    first, alone = _rows_alone(c)
    assert sum(first) >= vf.HCP_VACANCY_A_ROWS_MIN and min(alone) >= vf.HCP_VACANCY_A_ROWS_MIN
    assert max(alone) < vf.HCP_VACANCY_A_ROWS_LEAD * (sum(alone) - max(alone)) / 2
    lines, free = _hcp_vacancy_a_row_lines(c, '1', placed_before=0)
    assert lines is None and free is None


def test_a_long_faulted_basal_patch_is_kept_out_by_its_size():
    """The number of rows across a one-layer patch follows its outline, so a patch with a long axis does show
    a leading direction. Its rows are few for its vacancies (one per lattice line, whatever the line holds) and
    the bulk bound keeps it out."""
    import savi.venuFeat as vf
    c = record(basal_fault_patch(radius=30.0, span=8))
    survivors = sum(1 for r in c['coords'] if r[3] == 0 and r[5] == 1)
    first, alone = _rows_alone(c)
    assert max(alone) >= vf.HCP_VACANCY_A_ROWS_LEAD * (sum(alone) - max(alone)) / 2
    assert max(alone) < vf.HCP_VACANCY_A_ROWS_BULK * survivors
    lines, free = _hcp_vacancy_a_row_lines(c, '1', placed_before=0)
    assert lines is None and free is None


def test_few_rows_or_no_gain_keeps_the_pair_lines():
    small = record(a_platelet(3.5))
    assert _hcp_vacancy_a_row_lines(small, '1', placed_before=0)[0] is None            # fewer rows than the minimum
    c = record(a_platelet(10.0))
    n_rows = sum(1 for r in c['coords'] if r[3] == 0 and r[5] == 1)
    assert _hcp_vacancy_a_row_lines(c, '1', placed_before=n_rows)[0] is None             # places no more vacancies


def test_switch(monkeypatch):
    import savi.venuFeat as vf
    called = []
    monkeypatch.setattr(vf, '_hcp_vacancy_a_row_lines', lambda *a, **k: called.append(1) or (None, None))
    monkeypatch.setattr(vf, 'HCP_VACANCY_A_ROWS', False)
    c = record(a_platelet(6.0))
    vf.lineFeatsForCluster(c, '1', {}, {})
    assert not called


# ---- [0001] columns: a basal platelet that lacks one atom per column (a <c> vacancy loop)

def c_platelet(radius=10.0, closed=True, lopsided=False):
    """Two basal layers of empty sites on a disc; per column the sites v V v and, when closed, the two atoms
    that have moved towards the missing one (lopsided: the chain runs on to one side only, as temperature does)."""
    rows = []
    for p, layer in lattice_sites(radius + A):
        if abs(p[2]) > 1e-6 and abs(p[2] - C / 2) > 1e-6:
            continue
        if np.hypot(p[0], p[1]) > radius:
            continue
        up = np.array([0, 0, C])
        rows.append([*(CENTRE + p), 0, 1, 1])
        if not closed:
            continue
        for s in (-1, 1):
            rows.append([*(CENTRE + p + s * up), 0, 1, 0])
            rows.append([*(CENTRE + p + s * 0.62 * up), 1, 1, 0])
        if lopsided:
            for k in (2, 3):
                rows.append([*(CENTRE + p + k * up), 0, 1, 0])
                rows.append([*(CENTRE + p + (k - 0.3) * up), 1, 1, 0])
    return rows


def test_least_displacement_leaves_the_right_site_empty():
    from savi.venuFeat import _empty_sites
    assert _empty_sites([0, 1, 2, 3, 4], [0.4, 1.45, 2.55, 3.6]) == [2]
    assert _empty_sites([0, 1, 2], [0.3, 1.4]) == [2]
    assert _empty_sites([0, 1, 2], [0.6, 1.7]) == [0]
    assert _empty_sites([0, 1, 2, 3], [0.4, 2.6]) == [1, 2]
    assert _empty_sites([0, 1], [0.5]) == [1]


@pytest.mark.parametrize('lopsided', [False, True])
def test_every_column_of_a_closed_basal_platelet_gives_one_line_along_c(lopsided):
    from savi.venuFeat import _hcp_vacancy_c_row_lines
    c = record(c_platelet(lopsided=lopsided))
    survivors = [i for i, r in enumerate(c['coords']) if r[3] == 0 and r[5] == 1]
    lines, free = _hcp_vacancy_c_row_lines(c, '1', placed_before=0)
    assert lines is not None and len(lines) == len(survivors) and not free
    for ln in lines:
        assert abs(float(np.asarray(ln['eq'].t, float) @ [0, 0, 1])) > 0.999
        assert ln['defectCount'] == 1
        # placed at the site of the missing atom, wherever the chain of displaced atoms runs
        assert ln['mainPoints'][0][1] in survivors


def test_an_open_basal_platelet_gives_no_line():
    from savi.venuFeat import _hcp_vacancy_c_row_lines
    lines, free = _hcp_vacancy_c_row_lines(record(c_platelet(closed=False)), '1', placed_before=0)
    assert lines is None and free is None
