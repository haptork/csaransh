"""FCC fault-patch stream: C++ <-> Python patch equivalence on a synthetic
sheared disc, partial-mode forwarding, and the ribbon-parent relation."""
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

from savi.shockley_faults import shockley_partials, attach_shockley_faults, V112, LOOP_KEY

A = 3.615
NN, D111, BP = A / np.sqrt(2), A / np.sqrt(3), A / np.sqrt(6)


def _library():
    for p in (os.environ.get('ANUVIKAR_LIB'), TK / 'anuvikar' / '_build' / 'libanuvikar_shared.so',
              TK / 'anuvikar' / '_build_mac' / 'libanuvikar_shared.dylib'):
        if p and Path(p).exists():
            from ctypes import cdll
            if hasattr(cdll.LoadLibrary(str(p)), 'pyProcessFileFault'):
                return str(p)
    return None


def _reference_module(name='patches_fcc'):
    p = TK.parent / 'diagnostics' / 'fcc' / f'{name}.py'
    if not p.exists():
        return None
    sys.path[:0] = [str(p.parent), str(p.parent.parent)]
    spec = importlib.util.spec_from_file_location(name + '_ref', p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sheared_disc(path, cells=10, radius=10.0, shear=0.5, seed=1, inner=0.0):
    """FCC block with a Shockley-sheared disc on one (111) layer pair: atoms of
    the upper layer inside the disc move +shear*b_p along [1-21], the lower
    layer -shear*b_p (b_p = a/6[1-21]); small seeded noise everywhere."""
    base = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
    g = np.stack(np.meshgrid(*[np.arange(cells)] * 3, indexing='ij'), -1).reshape(-1, 3)
    X = ((g[:, None, :] + base[None]) * A).reshape(-1, 3)
    L = cells * A
    n = np.ones(3) / np.sqrt(3)
    e = np.array([1, -2, 1]) / np.sqrt(6)
    c = np.full(3, L / 2)
    h = (X - c) @ n
    m0 = 0                                         # the layer through the box centre
    lay = np.rint(h / D111).astype(int)
    rho = np.linalg.norm((X - c) - np.outer(h, n), axis=1)
    inside = rho < radius
    up, lo = inside & (lay == m0 + 1), inside & (lay == m0)
    X[up] += shear * BP * e
    X[lo] -= shear * BP * e
    if inner > 0:      # both partials passed inside rho < inner: total slip a/2[1-10]
        w = np.array([1., -1., 0.]) * A / 2 - BP * e
        X[up & (rho < inner)] += 0.5 * w
        X[lo & (rho < inner)] -= 0.5 * w
    X += np.random.default_rng(seed).normal(0, 0.02, X.shape)
    X = np.mod(X, L)
    with open(path, 'w') as f:
        f.write(f'ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n{len(X)}\nITEM: BOX BOUNDS pp pp pp\n')
        f.write(f'0 {L}\n0 {L}\n0 {L}\nITEM: ATOMS id x y z\n')
        for i, x in enumerate(X, 1):
            f.write(f'{i} {x[0]:.6f} {x[1]:.6f} {x[2]:.6f}\n')
    return X, L


def run(path, lib, cells=10, **kw):
    from savi.easy import process_xyz
    import pysrc.cascade_processor as cp
    get = cp.get_default_config

    def cfg(*a):
        c = get(*a); c['anuvikar_lib'] = lib; c['log_file_path'] = str(Path(path).parent / 'cpp.log'); return c
    with patch('pysrc.cascade_processor.get_default_config', cfg):
        return process_xyz(path, material=dict(structure='fcc', lat_param=A, xyz_file_type='LAMMPS-XYZ',
                                                xyz_column_start=2, is_ref=False, substrate='Cu'),
                           output_dir=Path(path).parent, visualize=False, safe_run_checks=False,
                           ignore_boundary_defects=False, run_dislocation_analysis=False,
                           run_ml_enrichment=False, n_cells_x=cells, n_cells_y=cells, n_cells_z=cells,
                           origin_type=0, origin_x=0.0, origin_y=0.0, origin_z=0.0, **kw)


def pairs(c):
    X = np.array([r[:3] for r in c['coords']], float)
    box = np.array(c['box'], float)
    S, D, pre = [], [], 0
    for cur in c['co_defects']:
        if cur - pre == 2:
            d = X[pre + 1] - X[pre]
            S.append(X[pre]); D.append(d - box * np.round(d / box))
        pre = cur
    return np.array(S).reshape(-1, 3), np.array(D).reshape(-1, 3), box


@unittest.skipIf(_library() is None, 'AnuVikar library with pyProcessFileFault not built')
class CppPythonEquivalence(unittest.TestCase):
    def test_sheared_disc_patches_match_reference(self):
        ref = _reference_module()
        if ref is None:
            self.skipTest('diagnostics/fcc/patches_fcc.py not available')
        lib = _library()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'disc.dump'
            sheared_disc(path)
            on = run(path, lib, fault_patch_stream=True, fault_unit_mode=0, fault_min_units=7)
            off = run(path, lib)
            low = run(path, lib, threshold_factor=0.10)
        # the stream adds keys only
        self.assertEqual({k: v for k, v in on.items() if not k.startswith('fault_')}.keys(), off.keys())
        self.assertEqual(on['coords'], off['coords'])
        self.assertNotIn('fault_patches', off)
        # reference on the field at t_low
        S, D, box = pairs(low)
        ref.set_lattice(A)
        U, _ = ref.units(S, D, box, 0.30, 25.0)
        self.assertGreater(len(U['K']), 0)
        key = lambda x: tuple(np.round(np.asarray(x, float), 2))
        ref_set = {(tuple(np.rint(ref.N111[k] * np.sqrt(3)).astype(int)), tuple(np.rint(ref.V112[v] * np.sqrt(6)).astype(int)),
                    key(S[b[0]]), key(S[b[1]])) for b, k, v in zip(U['B'], U['K'], U['var'])}
        nodes = on['fault_pairs']
        self.assertEqual(len(on['fault_patches']), 1)
        p = on['fault_patches'][0]
        self.assertEqual(p['plane'], [1, 1, 1])
        self.assertEqual(p['variant'], [1, -2, 1])
        cpp_set = {(tuple(p['plane']), tuple(p['variant']),
                    key(nodes[u[0]][:3]), key(nodes[u[1]][:3])) for u in p['units']}
        self.assertEqual(cpp_set, ref_set)
        self.assertGreaterEqual(p['n_units'], 7)
        self.assertTrue(all(n[7] == 2 for n in nodes))       # all sub-threshold, tagged
        self.assertEqual(len(nodes), len(p['nodes']))

    def test_all_neighbour_units_match_reference(self):
        ref = _reference_module('fault_equiv_allnb')
        if ref is None:
            self.skipTest('diagnostics/fcc/fault_equiv_allnb.py not available')
        lib = _library()
        for mode in (1, 2):
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / 'disc.dump'
                X, L = sheared_disc(path, shear=0.6)
                on = run(path, lib, fault_patch_stream=True, fault_unit_mode=mode, fault_min_units=6)
                low = run(path, lib, threshold_factor=0.10)
            box = np.asarray(on['box'], float)
            ref.P.set_lattice(A)
            M, o4 = ref.site_map_xyz(X, on['origin'], A, on['n_cells'], box)
            S, D, _ = pairs(low)
            units = ref.ref_units(mode, S, D, M, o4, A, np.asarray(on['n_cells']), box)
            want = ref.patches_from_units(units, box)
            got = {(tuple(p['plane']), tuple(p['variant']), frozenset(tuple(np.round(u[4:7], 2)) for u in p['units']))
                   for p in on['fault_patches']}
            self.assertEqual(got, want, f'mode {mode}')
            self.assertEqual([p['variant'] for p in on['fault_patches']], [[1, -2, 1]])
            self.assertEqual(on['fault_stream']['unit_mode'], mode)

    def test_annulus_inner_partial(self):
        from savi.shockley_faults import attach_shockley_faults
        lib = _library()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'ring.dump'
            sheared_disc(path, cells=12, radius=14.0, inner=7.0)
            on = run(path, lib, cells=12, fault_patch_stream=True, fault_unit_mode=0, fault_min_units=7)
        self.assertEqual(len(on['fault_patches']), 1)
        p = on['fault_patches'][0]
        self.assertEqual(p['variant'], [1, -2, 1])
        self.assertEqual([g['variant'] for g in p['inner']], [[1, -1, 0]])
        self.assertGreaterEqual(len(p['inner'][0]['units']), 7)
        attach_shockley_faults(on)
        ip = on['shockley_faults'][0]['inner_partials'][0]
        self.assertTrue(ip['is_partial'])
        self.assertEqual(ip['burgers_vector'], [2, -1, -1])           # a/2[1-10] - a/6[1-21]
        kinds = sorted(lp['loop_type'] for lp in on['loops']['shockley'])
        self.assertEqual(kinds, ['shockley_fault', 'shockley_partial_inner'])

    def test_no_shear_gives_nothing(self):
        lib = _library()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'perfect.dump'
            sheared_disc(path, shear=0.0)
            on = run(path, lib, fault_patch_stream=True)
        self.assertEqual(on['fault_patches'], [])
        self.assertEqual(on['fault_stream']['n_accepted'], 0)


class PartialModeForwarding(unittest.TestCase):
    def _cfg(self, structure, **kw):
        from savi.easy import process_xyz
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'f.dump'; p.touch()
            with patch('pysrc.cascade_processor.process_xyz_file', side_effect=RuntimeError('captured')) as call:
                with self.assertRaisesRegex(RuntimeError, 'captured'):
                    process_xyz(p, material=dict(structure=structure, lat_param=3.6), output_dir=d,
                                visualize=False, **kw)
                return call.call_args.args[2]

    def test_partial_mode_requests_stream_for_fcc_only(self):
        self.assertTrue(self._cfg('fcc', detect_partials=True).get('fault_patch_stream'))
        self.assertNotIn('fault_patch_stream', self._cfg('fcc'))
        self.assertNotIn('fault_patch_stream', self._cfg('bcc', detect_partials=True))
        c = self._cfg('fcc', detect_partials=True, fault_threshold_factor=0.08, fault_min_units=9,
                      fault_unit_mode=0, fault_require_opposite=True)
        self.assertEqual((c['fault_threshold_factor'], c['fault_min_units'], c['fault_unit_mode'],
                          c['fault_require_opposite']), (0.08, 9, 0, True))
        self.assertNotIn('fault_patch_stream', self._cfg('fcc', detect_partials=True, fault_patch_stream=False))


def _patch(plane, variant, mids):
    return dict(plane=list(plane), variant=list(variant), height=0.0, layer_pair=0, n_units=len(mids),
                nodes=list(range(len(mids))), units=[[0, 0, 1.0, 5.0, *m] for m in mids])


def _disc(centre, n, radius, step=2.0):
    n = np.asarray(n, float) / np.linalg.norm(n)
    e1 = np.cross(n, [1, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    g = np.arange(-radius, radius + 1e-9, step)
    return [list(centre + x * e1 + y * e2) for x in g for y in g if x * x + y * y <= radius ** 2]


class RibbonParent(unittest.TestCase):
    def test_partials_of_half_110(self):
        b6 = np.array([3, 3, 0])
        self.assertEqual(sorted(shockley_partials(b6, [-1, 1, 1])), [(1, 2, -1), (2, 1, 1)])
        self.assertEqual(sorted(shockley_partials(b6, [1, -1, 1])), [(1, 2, 1), (2, 1, -1)])
        self.assertEqual(shockley_partials(b6, [1, 1, 1]), [])            # plane does not contain b
        for n in ([-1, 1, 1], [1, -1, 1]):
            for v in shockley_partials(b6, n):
                self.assertIn(tuple(b6 - np.array(v)), {tuple(x) for x in V112})

    def _cascade(self, patches):
        # perfect 1/2[110] loop: square contour in (1-10) around the origin region
        c0 = np.array([30., 30., 30.])
        loop_pts = [list(c0 + np.array(p)) for p in ([0, 0, -10], [7, 7, -10], [7, 7, 10], [0, 0, 10], [0, 0, -10])]
        lp = dict(loop_index=0, points=loop_pts, orient_full=np.array([1, 1, 0]), burgers_type='1/2<110>',
                  length=1.0, component_size=50)
        return dict(structure='fcc', lat_param=A, box=[60., 60., 60.], loops={'1': [lp]},
                    fault_pairs=[[0, 0, 0, 0, 0, 0, 0.5, 2]] * 400, fault_patches=patches)

    def test_ribbon_free_and_stair_rod(self):
        c0 = np.array([30., 30., 30.])
        rim = c0 + np.array([7., 7., 0.])                     # a point of the loop contour
        near_a = _disc(rim + np.array([1., -1., 1.]) / np.sqrt(3) * 3.0 + np.array([0, 0, 0.]), [-1, 1, 1], 3.0)
        near_b = _disc(rim + np.array([1., -1., -1.]) / np.sqrt(3) * 3.0, [1, -1, 1], 3.0)
        far = _disc(c0 + np.array([-20., 10., 0.]), [1, 1, 1], 3.0)
        wrong = _disc(rim + np.array([0., 0., 1.]), [-1, 1, 1], 3.0)
        cas = self._cascade([_patch([-1, 1, 1], [2, 1, 1], near_a),       # partial of +b on (-111)
                             _patch([1, -1, 1], [-1, -2, -1], near_b),    # partial of -b on (1-11)
                             _patch([1, 1, 1], [1, -2, 1], far),          # no parent nearby
                             _patch([-1, 1, 1], [-1, 1, -2], wrong)])     # near, not a partial of +-b
        s = attach_shockley_faults(cas)
        roles = [r['role'] for r in cas['shockley_faults']]
        self.assertEqual(roles, ['ribbon', 'ribbon', 'free_loop', 'free_loop'])
        self.assertEqual(s, dict(n_patches=4, n_ribbons=2, n_frank_rim=0, n_free=2))
        r0, r1 = cas['shockley_faults'][:2]
        self.assertEqual(r0['parent'], dict(cid='1', loop_index=0))
        self.assertEqual(r0['trailing_partial'], [1, 2, -1])             # b - v, b = a/6[330]
        self.assertEqual(r1['parent_burgers'], [-1, -1, 0])
        self.assertEqual(r1['trailing_partial'], [-2, -1, 1])
        lp = cas['loops']['1'][0]
        self.assertEqual([r['patch_index'] for r in lp['ribbons']], [0, 1])
        self.assertTrue(lp['dissociation_analysis']['is_dissociated'])
        sr = r0['stair_rod'][0]
        self.assertEqual(sr['type'], '1/6<110>')                         # (211) - (121) = (1-10)
        self.assertEqual(np.abs(np.cross(sr['line_direction'], [1, 1, 0])).sum(), 0)   # along b
        free = cas['loops'][LOOP_KEY]
        self.assertEqual([f['comp_label'] for f in free], [2, 3])
        self.assertEqual(free[0]['burgers_type'], '1/6<112>')
        self.assertEqual(free[0]['loop_type'], 'shockley_fault')
        self.assertFalse(cas['shockley_faults'][3]['near_loops'][0]['variant_is_partial_of_b'])

    def test_frank_rim(self):
        c0 = np.array([30., 30., 30.])
        n = np.array([1., 1., 1.]) / np.sqrt(3)
        e1 = np.array([1., -1., 0.]) / np.sqrt(2); e2 = np.cross(n, e1)
        ring = [list(c0 + 12 * (np.cos(t) * e1 + np.sin(t) * e2)) for t in np.linspace(0, 2 * np.pi, 25)]
        lp = dict(loop_index=0, points=ring, orient_full=np.array([1, 1, 1]), burgers_type='1/3<111>',
                  length=75.0, component_size=117)
        rim = c0 + 12 * e1
        above = rim + 3.5 * n                 # 1.7 layer spacings above the loop plane: outside its fault layer
        cas = dict(structure='fcc', lat_param=A, box=[60., 60., 60.], loops={'1': [lp]},
                   fault_pairs=[[0, 0, 0, 0, 0, 0, 0.5, 2]] * 100,
                   fault_patches=[_patch([1, -1, 1], [1, 2, 1], _disc(above, [1, -1, 1], 3.0)),   # 1/3[111] - 1/6[121] = 1/6[101]
                                  _patch([1, 1, 1], [1, -2, 1], _disc(rim, [1, 1, 1], 3.0)),      # on the habit: not a rim
                                  _patch([1, -1, 1], [1, 2, 1], _disc(rim, [1, -1, 1], 1.5))])    # in the fault layer itself
        s = attach_shockley_faults(cas)
        r0, r1, r2 = cas['shockley_faults']
        self.assertEqual(r0['role'], 'frank_rim')
        self.assertEqual(r0['stair_rod_a6'], [1, 0, 1])
        self.assertGreaterEqual(r0['outside_fault_layers'], 0.5)
        self.assertEqual(r1['role'], 'free_loop')
        # a patch made of bonds that touch the loop's own layer is the Frank fault seen on the
        # inclined plane, not glide on it: attached, not a rim, not a loop
        self.assertEqual(r2['role'], 'frank_layer')
        self.assertLess(r2['outside_fault_layers'], 0.5)
        self.assertEqual((s['n_frank_rim'], s['n_free'], s['n_frank_layer']), (1, 1, 1))
        self.assertEqual(len(cas['loops']['1'][0]['frank_rim']), 1)
        self.assertEqual(len(cas['loops']['1'][0]['frank_layer']), 1)

    def test_non_fcc_and_no_stream_untouched(self):
        cas = self._cascade([])
        cas['structure'] = 'bcc'
        self.assertEqual(attach_shockley_faults(cas)['n_patches'], 0)
        cas = self._cascade([]); cas.pop('fault_patches')
        attach_shockley_faults(cas)
        self.assertNotIn('shockley_faults', cas)


if __name__ == '__main__':
    unittest.main()
