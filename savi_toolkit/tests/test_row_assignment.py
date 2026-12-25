"""HCP row-consistent assignment inside AnuVikar (pyProcessFileRowAssignment)
on small synthetic HCP blocks: an inserted c platelet and an inserted c+a
platelet are re-assigned (one sheet, no vacancy); an <a> platelet and a
vacancy platelet are declined; with an <a> and a c domain in one box only the
c region is re-assigned. Also: easy.process_xyz mode routing."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

TK = Path(__file__).resolve().parents[1]
sys.path.append(str(TK / 'anuvikar'))

A, C = 3.234, 5.168
P = np.array([A, A * np.sqrt(3), C])
BASIS = np.array([[0, 0, 0], [.5, 1 / 6, .5], [.5, .5, 0], [0, 2 / 3, .5]])
ROW_C, ROW_CA0, ROW_A = (0., 0., 1.), (1., 0., 1.), (1., 0., 0.)


def _library():
    for p in (os.environ.get('ANUVIKAR_LIB'), TK / 'anuvikar' / '_build' / 'libanuvikar_shared.so',
              TK / 'anuvikar' / '_build_mac' / 'libanuvikar_shared.dylib'):
        if p and Path(p).exists():
            from ctypes import cdll
            if hasattr(cdll.LoadLibrary(str(p)), 'pyProcessFileRowAssignment'):
                return str(p)
    return None


def lattice(cells):
    g = np.stack(np.meshgrid(*[np.arange(n) for n in cells], indexing='ij'), -1).reshape(-1, 3)
    return ((g[:, None, :] + BASIS[None]) * P).reshape(-1, 3), np.asarray(cells) * P


def platelet(X, L, row, centre, normal, radius, sign=+1, amp=0.8):
    """Insert (sign=+1) or remove (sign=-1) one atom on every lattice row of
    direction `row` whose crossing with the plane (centre, normal) lies within
    `radius`; the atoms of the row move along it by |T|/2 * amp * exp(-(d-|T|/4)/(|T|/2))
    away from (insertion) or towards (removal) the crossing."""
    T = np.asarray(row) * P
    Tn = np.linalg.norm(T)
    t = T / Tn
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    d = X - centre
    d -= L * np.rint(d / L)
    s = (d @ n) / (t @ n)                      # position along the row from the crossing
    cross = d - np.outer(s, t)                 # crossing point relative to centre
    rho = np.linalg.norm(cross - np.outer(cross @ n, n), axis=1)
    key = np.round(cross, 2)
    X = X.copy()
    keep = np.ones(len(X), bool)
    extra = []
    for k in np.unique(key[rho < radius], axis=0):
        on = np.flatnonzero(np.all(key == k, axis=1) & (rho < radius))
        so = s[on]
        if sign > 0:
            ref = 0.0
            extra.append(centre + k)
        else:
            j = on[np.argmin(np.abs(so + Tn / 4))]
            keep[j] = False
            ref = s[j]
        for i in on:
            if not keep[i]:
                continue
            r = s[i] - ref
            h = amp * np.exp(-(abs(r) - Tn / 4) / (Tn / 2)) if sign > 0 else \
                amp * np.exp(-(abs(r) - Tn) / (Tn / 2))
            X[i] += sign * np.sign(r) * Tn / 2 * min(h, amp) * t
    X = np.vstack([X[keep]] + ([np.array(extra)] if extra else []))
    return np.mod(X, L), len(extra) if sign > 0 else -int((~keep).sum())


def write_dump(path, X, L, seed=3):
    X = np.mod(X + np.random.default_rng(seed).normal(0, 0.02, X.shape), L)
    with open(path, 'w') as f:
        f.write(f'ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n{len(X)}\nITEM: BOX BOUNDS pp pp pp\n')
        f.write(f'0 {L[0]}\n0 {L[1]}\n0 {L[2]}\nITEM: ATOMS id x y z\n')
        for i, x in enumerate(X, 1):
            f.write(f'{i} {x[0]:.6f} {x[1]:.6f} {x[2]:.6f}\n')


def anuvikar(path, lib, cells, mode, info_extra=None, cfg_extra=None):
    import pysrc.cascade_processor as cp
    info, extra = cp.get_info_templates()
    info.update(structure='hcp', lat_param=A, lat_c=C, xyz_file_type='LAMMPS-XYZ', xyz_column_start=2,
                is_ref=False, xyz_file=str(path), n_cells_x=int(cells[0]), n_cells_y=int(cells[1]),
                n_cells_z=int(cells[2]))
    info.update(info_extra or {})
    extra['input_source'] = str(path)
    cfg = cp.get_default_config()
    cfg.update(anuvikar_lib=lib, safe_run_checks=False, ignore_boundary_defects=False,
               log_file_path=os.devnull, row_assignment=mode)
    cfg.update(cfg_extra or {})
    ok, d = cp.process_xyz_file(info, extra, cfg)
    assert ok, d
    return d


def doubles(d):
    """vacancy entries of groups with >= 2 interstitials = multiply occupied sites;
    real vacancies = single vacancy entries"""
    co, first, dbl, vac = d['coords'], 0, [], []
    for end in d['co_defects']:
        idx = list(range(first, end))
        if len(idx) == 1 and co[idx[0]][3] == 0:
            vac.append(co[idx[0]][:3])
        elif len(idx) >= 3:
            dbl += [co[i][:3] for i in idx if co[i][3] == 0]
        first = end
    return np.array(dbl).reshape(-1, 3), np.array(vac).reshape(-1, 3)


@unittest.skipIf(_library() is None, 'AnuVikar library with pyProcessFileRowAssignment not built')
class RowAssignmentSynthetic(unittest.TestCase):
    lib = _library()

    def frames(self, cells, plates):
        X, L = lattice(cells)
        net = 0
        for args in plates:
            X, k = platelet(X, L, *args)
            net += k
        tmp = tempfile.mkdtemp()
        path = Path(tmp) / 'frame.dump'
        write_dump(path, X, L)
        return (anuvikar(path, self.lib, cells, 'off'), anuvikar(path, self.lib, cells, 'auto'), L, net)

    def accepted(self, d):
        return [r for r in d['row_assignment']['regions'] if r['accepted']]

    def check_sheet(self, off, auto, L, net, axis, centre, normal):
        # the switched atoms may form one region per cap (caps further apart than the link)
        acc = self.accepted(auto)
        self.assertGreaterEqual(len(acc), 1, auto['row_assignment'])
        self.assertEqual({r['axis'] for r in acc}, {axis})
        self.assertEqual(auto['row_assignment']['status'], 'applied')
        self.assertEqual((auto['n_sia'], auto['n_vac']), (net, 0))
        dbl, vac = doubles(auto)
        self.assertEqual(len(vac), 0)
        self.assertEqual(len(dbl), net)
        h = lambda pts: np.abs(((pts - centre - L * np.rint((pts - centre) / L)) @ np.asarray(normal)))
        dbl0, _ = doubles(off)
        # one sheet: every doubly occupied site within half a row translation of the habit plane;
        # the nearest-site reading spreads further (two caps)
        T = np.linalg.norm(np.asarray(axis_vec[axis]) * P)
        self.assertLessEqual(h(dbl).max(), T / 2 + 0.1)
        self.assertGreater(h(dbl0).max(), h(dbl).max())

    def test_c_platelet_one_sheet_no_vacancy(self):
        cells = (12, 7, 10)
        X, L = lattice(cells)
        centre = L / 2 + np.array([0, 0, C / 4])
        off, auto, L, net = self.frames(cells, [(ROW_C, centre, (0, 0, 1), 9.0)])
        self.check_sheet(off, auto, L, net, 'c', centre, (0, 0, 1))

    def test_ca_platelet_one_sheet_no_vacancy(self):
        cells = (12, 7, 10)
        X, L = lattice(cells)
        centre = L / 2 + np.array([0, 0, C / 4])
        off, auto, L, net = self.frames(cells, [(ROW_CA0, centre, (0, 0, 1), 9.0)])
        self.check_sheet(off, auto, L, net, 'c+a_0', centre, (0, 0, 1))

    def test_a_platelet_and_vacancy_platelet_declined(self):
        cells = (12, 7, 10)
        X, L = lattice(cells)
        for plate in [(ROW_A, L / 2 + np.array([A / 4, 0, 0]), (1, 0, 0), 9.0),
                      (ROW_C, L / 2 + np.array([0, 0, C / 4]), (0, 0, 1), 9.0, -1)]:
            off, auto, _, _ = self.frames(cells, [plate])
            ra = auto['row_assignment']
            self.assertEqual(self.accepted(auto), [], ra)
            self.assertNotEqual(ra['status'], 'applied')
            strip = lambda d: {k: v for k, v in d.items() if k != 'row_assignment'}
            self.assertEqual(strip(off), strip(auto))

    def test_two_domains_only_c_region(self):
        cells = (22, 7, 10)
        X, L = lattice(cells)
        cc = np.array([L[0] / 4, L[1] / 2, L[2] / 2 + C / 4])
        ca = np.array([3 * L[0] / 4 + A / 4, L[1] / 2, L[2] / 2])
        off, auto, L, net = self.frames(cells, [(ROW_C, cc, (0, 0, 1), 8.0), (ROW_A, ca, (1, 0, 0), 8.0)])
        acc = self.accepted(auto)
        self.assertEqual({r['axis'] for r in acc}, {'c'})
        for r in acc:
            self.assertLess(abs(r['centre'][0] - L[0] / 4), L[0] / 8)
        # the <a> half of the box is untouched
        half = lambda d: sorted(tuple(np.round(p[:4], 3)) for p in d['coords'] if p[0] > L[0] / 2)
        self.assertEqual(half(off), half(auto))
        self.assertTrue(len(half(off)) > 0)
        self.assertEqual(len(doubles(auto)[1][doubles(auto)[1][:, 0] < L[0] / 2]), 0)


    def ca_frame(self):
        cells = (12, 7, 10)
        X, L = lattice(cells)
        centre = L / 2 + np.array([0, 0, C / 4])
        X, net = platelet(X, L, ROW_CA0, centre, (0, 0, 1), 9.0)
        path = Path(tempfile.mkdtemp()) / 'frame.dump'
        write_dump(path, X, L)
        return path, cells, L, net

    def test_row_targets_move_along_the_row_only(self):
        # every applied move is one zigzag out-of-plane hop of the axis row
        path, cells, L, net = self.ca_frame()
        d = anuvikar(path, self.lib, cells, 'auto', cfg_extra=dict(row_assign_record_atoms=True))
        md = np.array(d['row_assignment']['moved_detail'], float)
        self.assertGreater(len(md), 0)
        T = np.asarray(ROW_CA0) * P
        t = T / np.linalg.norm(T)
        dv = md[:, 6:9] - md[:, 3:6]
        dv -= L * np.rint(dv / L)
        lat = np.linalg.norm(dv - np.outer(dv @ t, t), axis=1)
        self.assertTrue(np.allclose(np.abs(dv[:, 2]), C / 2, atol=0.05))
        self.assertTrue(np.all(lat < A / (2 * np.sqrt(3)) + 0.1), lat.max())
        self.assertEqual(d['row_assignment']['n_moved_beyond_nn'], 0)

    def test_equivalent_origin_gives_identical_result(self):
        # (1/2, 1/2, 0) is a lattice translation of the orthohexagonal cell: forcing it
        # instead of the fitted origin must not change 'off' or 'auto'
        path, cells, L, net = self.ca_frame()
        out = {}
        for mode in ('off', 'auto'):
            fit = anuvikar(path, self.lib, cells, mode)
            O = np.array(fit['origin'], float)
            res = []
            for o in (O, O + [0.5, 0.5, 0.0]):
                d = anuvikar(path, self.lib, cells, mode, info_extra=dict(
                    origin_x=float(o[0]), origin_y=float(o[1]), origin_z=float(o[2]), origin_type=0))
                key = sorted(tuple(np.round(np.mod(np.array(p[:3]), L), 2)) + (p[3],) for p in d['coords'])
                ra = d.get('row_assignment') or {}
                res.append((d['n_sia'], d['n_vac'], key, ra.get('status'), ra.get('moved')))
            self.assertEqual(res[0], res[1], mode)
            out[mode] = res[0]
        self.assertEqual(out['auto'][:2], (net, 0))


axis_vec = {'c': ROW_C, 'c+a_0': ROW_CA0}


class RowAssignmentRouting(unittest.TestCase):
    def call(self, **kw):
        from savi.easy import process_xyz
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'frame.dump'
            path.write_text('ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n'
                            '0 6\n0 10.4\n0 9.8\nITEM: ATOMS id x y z\n1 0 0 0\n')
            with patch('pysrc.cascade_processor.process_xyz_file', side_effect=RuntimeError('captured')) as call:
                with self.assertRaisesRegex(RuntimeError, 'captured'):
                    process_xyz(path, material=dict(structure='hcp', lat_param=3., lat_c=4.9), output_dir=directory,
                                visualize=False, n_cells_x=2, n_cells_y=2, n_cells_z=2, **kw)
            return call.call_args[0][2]

    def test_modes_reach_anuvikar(self):
        self.assertEqual(self.call()['row_assignment'], 'auto')
        self.assertEqual(self.call(row_assignment='off')['row_assignment'], 'off')
        self.assertEqual(self.call(row_assign_t0=0.6)['row_assign_t0'], 0.6)
        self.assertEqual(self.call(row_assign_targets='any')['row_assign_targets'], 'any')
        self.assertEqual(self.call(row_assign_decision='patch')['row_assign_decision'], 'patch')
        with self.assertRaises(TypeError):   # legacy re-read options removed (WP 8)
            self.call(row_assignment='auto', reassign_hcp_rows=True)
        with self.assertRaises(ValueError):
            self.call(row_assignment='legacy')
        with self.assertRaises(ValueError):
            self.call(row_assignment='rows')


if __name__ == '__main__':
    unittest.main()
