"""FCC Frank jump (AnuVikar frankJump.cpp) and vacancy Frank loops
(savi.fcc_vacancy_frank): synthetic {111} vacancy platelet fires, non-Frank
vacancy clusters do not, the switch only adds keys, and the C++ record equals
the live toolkit's fcc_frank.py on the same atoms (when that module is present)."""
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

TK = Path(__file__).resolve().parents[1]
sys.path.append(str(TK / 'anuvikar'))

from savi.fcc_vacancy_frank import frank_verdict, depth_quantities

A = 3.615
D111 = A / np.sqrt(3)
N = np.ones(3) / np.sqrt(3)
LIVE_FRANK = TK / 'tests' / 'reference' / 'fcc_frank.py'  # independent Python reference snapshot


def _library():
    for p in (os.environ.get('ANUVIKAR_LIB'), TK / 'anuvikar' / '_build' / 'libanuvikar_shared.so',
              TK / 'anuvikar' / '_build_mac' / 'libanuvikar_shared.dylib'):
        if p and Path(p).exists():
            from ctypes import cdll
            if hasattr(cdll.LoadLibrary(str(p)), 'pyFrankJumpConfig'):
                return str(p)
    return None


def block(path, kind='frank', cells=12, radius=9.0, seed=3, lump=False):
    """FCC block; kind 'frank': one (111) layer removed inside a disc and the
    neighbouring layers (|m| <= 4) collapsed by d111/2 each towards it;
    'perfect': same disc, but the sides slip by +-b/2 with b = a/2[110]
    (normal part d111, in-plane part a/sqrt6); 'void': a compact sphere of
    vacancies. ``lump``: also remove a block of atoms three layers thick over
    one sector of the rim, so that the vacancies as a whole are no thin sheet.
    Small seeded noise; returns positions and box length."""
    base = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
    g = np.stack(np.meshgrid(*[np.arange(cells)] * 3, indexing='ij'), -1).reshape(-1, 3)
    X = ((g[:, None, :] + base[None]) * A).reshape(-1, 3)
    L = cells * A
    c = X[np.argmin(np.linalg.norm(X - L / 2, axis=1))]          # a lattice site
    rel = X - c
    hgt = rel @ N
    lay = np.rint(hgt / D111).astype(int)
    rho = np.linalg.norm(rel - np.outer(hgt, N), axis=1)
    if kind == 'void':
        keep = np.linalg.norm(rel, axis=1) > radius * 0.6
    else:
        keep = ~((lay == 0) & (rho < radius))
        inside = (rho < radius) & (lay != 0) & (np.abs(lay) <= 4)
        if kind == 'frank':
            X[inside] -= np.sign(lay[inside])[:, None] * (D111 / 2) * N
        else:
            b = np.array([1., 1., 0.]) * A / 2
            X[inside] -= np.sign(lay[inside])[:, None] * b / 2
    if lump:
        u = np.array([1., -1., 0.]) / np.sqrt(2)
        keep &= ~((lay >= 1) & (lay <= 3) & (rho > 0.75 * radius) & (rho < 1.15 * radius) & (rel @ u > 0.8 * rho))
    X = X[keep]
    X = X + np.random.default_rng(seed).normal(0, 0.02, X.shape)
    X = np.mod(X, L)
    with open(path, 'w') as f:
        f.write(f'ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n{len(X)}\nITEM: BOX BOUNDS pp pp pp\n')
        f.write(f'0 {L}\n0 {L}\n0 {L}\nITEM: ATOMS id x y z\n')
        for i, x in enumerate(X, 1):
            f.write(f'{i} {x[0]:.6f} {x[1]:.6f} {x[2]:.6f}\n')
    return X, L


def run(path, lib, cells=12, **kw):
    from savi.easy import process_xyz
    import pysrc.cascade_processor as cp
    get = cp.get_default_config

    def cfg(*a):
        c = get(*a); c['anuvikar_lib'] = lib; c['log_file_path'] = str(Path(path).parent / 'cpp.log'); return c
    with patch('pysrc.cascade_processor.get_default_config', cfg):
        return process_xyz(path, material=dict(structure='fcc', lat_param=A, xyz_file_type='LAMMPS-XYZ',
                                                xyz_column_start=2, is_ref=False, substrate='Cu'),
                           output_dir=Path(path).parent, visualize=False, safe_run_checks=False,
                           ignore_boundary_defects=False, run_ml_enrichment=False,
                           n_cells_x=cells, n_cells_y=cells, n_cells_z=cells,
                           origin_type=0, origin_x=0.0, origin_y=0.0, origin_z=0.0, **kw)


class Rule(unittest.TestCase):
    def host(self, jump, sign=-1):
        return dict(sign=sign, normal=N.tolist(),
                    depths=[dict(depth_layers=d, positive_samples=20, negative_samples=20, jump=list(j))
                            for d, j in zip((1, 2, 3), jump)])

    def test_frank_and_perfect(self):
        frank = [-D111 * N * f for f in (0.95, 0.85, 0.75)]
        ok, q, why = frank_verdict(self.host(frank), A)
        self.assertTrue(ok, why)
        self.assertAlmostEqual(q[0]['population_sign_times_normal_fraction'], 0.95)
        t = np.array([1., -2., 1.]) / np.sqrt(6) * A / np.sqrt(6)          # a/6<112> in (111)
        perfect = [-D111 * N + t] * 3
        ok, q, why = frank_verdict(self.host(perfect), A)
        self.assertFalse(ok)
        self.assertTrue(why.startswith('tangent_ratio'), why)
        self.assertAlmostEqual(q[0]['tangent_to_normal_ratio'], 1 / np.sqrt(2), places=6)
        # an interstitial-sense jump on a vacancy sheet is not a vacancy Frank loop
        ok, _, why = frank_verdict(self.host([D111 * N] * 3), A)
        self.assertFalse(ok)
        self.assertEqual(len(depth_quantities(self.host(frank), A)), 3)


@unittest.skipIf(_library() is None, 'AnuVikar library with pyFrankJumpConfig not built')
class Synthetic(unittest.TestCase):
    def test_platelet_fires_and_switch_adds_keys_only(self):
        lib = _library()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'frank.dump'
            X, L = block(path, 'frank')
            on = run(path, lib)
            off = run(path, lib, fcc_vacancy_frank='off')
        fj = on['frank_jump']
        self.assertEqual(fj['status'], 'evaluated')
        self.assertEqual(len(fj['hosts']), 1)
        h = fj['hosts'][0]
        self.assertEqual(h['sign'], -1)
        self.assertEqual(np.rint(np.asarray(h['normal']) * np.sqrt(3)).astype(int).tolist(), [1, 1, 1])
        ok, q, why = frank_verdict(h, A)
        self.assertTrue(ok, why)
        for x in q:
            self.assertAlmostEqual(x['population_sign_times_normal_fraction'], 1.0, delta=0.05)
        vf = [lp for l in on['loops'].values() for lp in l if lp.get('line_source') == 'frank_jump']
        self.assertEqual(len(vf), 1)
        lp = vf[0]
        self.assertEqual((lp['loop_type'], lp['burgers_type']), ('vacancy', '1/3<111>'))
        self.assertEqual(sorted(np.abs(lp['orient_full']).tolist()), [1, 1, 1])
        self.assertGreater(lp['length'], 0.6 * 2 * np.pi * 9.0)
        self.assertLess(lp['length'], 1.3 * 2 * np.pi * 9.0)
        self.assertEqual(on['loop_stats']['by_type']['vacancy']['total_loops'], 1)
        # off: no record; on adds keys only, defects untouched
        self.assertNotIn('frank_jump', off)
        self.assertEqual(on['coords'], off['coords'])
        self.assertEqual(set(on) - set(off), {'frank_jump', 'vacancy_frank'})

    def test_sheet_inside_a_cluster_that_is_no_sheet(self):
        # the vacancies as a whole fail the sheet test; the part on one {111} layer is measured
        lib = _library()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'lump.dump'
            block(path, 'frank', lump=True)
            c = run(path, lib)
            plain = Path(d) / 'plain.dump'
            block(plain, 'frank')
            ref = run(plain, lib)
        n_sheet = ref['frank_jump']['hosts'][0]['count']
        h, = c['frank_jump']['hosts']
        self.assertTrue(h['sub_sheet'])
        self.assertNotIn('sub_sheet', ref['frank_jump']['hosts'][0])
        self.assertEqual(h['count'], n_sheet)
        self.assertGreater(sum(1 for r in c['coords'] if not r[3] and r[5]), n_sheet + 10)   # the lump is there
        ok, q, why = frank_verdict(h, A)
        self.assertTrue(ok, why)
        vf = [lp for l in c['loops'].values() for lp in l if lp.get('line_source') == 'frank_jump']
        self.assertEqual(len(vf), 1)
        self.assertEqual((vf[0]['burgers_type'], vf[0]['component_size']), ('1/3<111>', n_sheet))
        self.assertTrue(vf[0]['frank_jump']['sub_sheet'])
        self.assertTrue(c['vacancy_frank']['hosts'][0]['sub_sheet'])

    def test_non_frank_vacancy_clusters_do_not_fire(self):
        lib = _library()
        with tempfile.TemporaryDirectory() as d:
            for kind in ('perfect', 'void'):
                path = Path(d) / f'{kind}.dump'
                block(path, kind)
                c = run(path, lib)
                vf = [lp for l in c['loops'].values() for lp in l if lp.get('line_source') == 'frank_jump']
                self.assertEqual(vf, [], kind)
                if kind == 'void':
                    self.assertEqual(c['frank_jump']['hosts'], [])
                else:
                    self.assertTrue(all(h['verdict'].startswith('tangent_ratio')
                                        for h in c['vacancy_frank']['hosts']), c['vacancy_frank'])

    @unittest.skipIf(not LIVE_FRANK.exists(), 'live savi/fcc_frank.py not present')
    def test_record_equals_live_module(self):
        spec = importlib.util.spec_from_file_location('live_fcc_frank', LIVE_FRANK)
        live = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(live)
        lib = _library()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'frank.dump'
            X, L = block(path, 'frank')
            c = run(path, lib, frank_jump_signs=3)
        ref = live.analyze_fcc_frank_field(X, [L] * 3, 12, c, (0, 0, 0))
        mine = {(str(h['cluster']), h['sign']): h for h in c['frank_jump']['hosts']}
        theirs = {(r['cluster'], r['sign']): r for r in ref['regions']}
        self.assertEqual(set(mine), set(theirs))
        for k, r in theirs.items():
            m = mine[k]
            self.assertEqual(m['coord_indices'], r['coord_indices'])
            np.testing.assert_allclose(m['normal'], r['normal'], atol=1e-6)   # printed to 6 dp
            self.assertAlmostEqual(m['radius_quantile_80'], r['radius_quantile_80'], places=4)
            self.assertAlmostEqual(m['projected_hull_area'], r['projected_hull_area'], places=3)
            rd = {x['depth_layers']: x for x in r['depths']}
            self.assertEqual([x['depth_layers'] for x in m['depths']], sorted(rd))
            for x in m['depths']:
                y = rd[x['depth_layers']]
                self.assertEqual((x['positive_samples'], x['negative_samples']),
                                 (y['positive_samples'], y['negative_samples']))
                np.testing.assert_allclose(x['jump'], y['jump'], atol=1e-4)


if __name__ == '__main__':
    unittest.main()
