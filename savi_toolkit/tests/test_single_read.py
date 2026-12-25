"""One frame in, one read: after AnuVikar returns, no Python code opens the atom file.

Small synthetic HCP (c platelet, row assignment 'auto' and 'off'), FCC and BCC
frames go through easy.process_xyz with the real library while every open() of
the frame is recorded, with the default config and with the acceptance runner's
(ignore_boundary_defects=False, which turns on the HCP population audit; the
audit takes the atom count from AnuVikar's n_atoms_read). A probe open after
each run checks that the hook itself sees reads.
"""
import builtins
import io
import os
import sys
import tempfile
import traceback
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_row_assignment import _library, lattice, platelet, write_dump, ROW_C, P  # noqa: E402

LIB = _library()


def cubic_dump(path, structure, a, cells, extra):
    basis = {'bcc': [[0, 0, 0], [.5, .5, .5]],
             'fcc': [[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]}[structure]
    g = np.stack(np.meshgrid(*[np.arange(cells)] * 3, indexing='ij'), -1).reshape(-1, 3)
    X = ((g[:, None, :] + np.asarray(basis)[None]) * a).reshape(-1, 3)
    L = np.full(3, cells * a)
    X = np.vstack([X, np.asarray(extra, float) * a])
    write_dump(path, X, L)


class SingleRead(unittest.TestCase):
    def run_frame(self, path, material, **kw):
        import pysrc.cascade_processor as cp
        from savi.easy import process_xyz
        target = os.path.realpath(path)
        state = dict(returned=False)
        reads = []
        real_open, real_os_open, real_process = builtins.open, os.open, cp.process_xyz_file

        def record(file):
            if (state['returned'] and isinstance(file, (str, bytes, os.PathLike))
                    and os.path.realpath(os.fsdecode(file)) == target):
                reads.append([f.name for f in traceback.extract_stack()[:-2]])

        def hooked_open(file, *a, **k):
            record(file)
            return real_open(file, *a, **k)

        def hooked_os_open(file, *a, **k):
            record(file)
            return real_os_open(file, *a, **k)

        def process(*a, **k):
            out = real_process(*a, **k)
            state['returned'] = True
            return out

        def config():
            cfg = cp._get_default_config_unpatched()
            cfg.update(anuvikar_lib=LIB, log_file_path=os.devnull)
            return cfg

        cp._get_default_config_unpatched = getattr(cp, '_get_default_config_unpatched', cp.get_default_config)
        with ExitStack() as stack:
            stack.enter_context(patch('pysrc.cascade_processor.get_default_config', side_effect=config))
            stack.enter_context(patch('pysrc.cascade_processor.process_xyz_file', side_effect=process))
            stack.enter_context(patch('builtins.open', hooked_open))
            stack.enter_context(patch('io.open', hooked_open))
            stack.enter_context(patch('os.open', hooked_os_open))
            cascade = process_xyz(path, material=material, output_dir=os.path.dirname(path), visualize=False,
                                  dislocations_only=True, detect_partials=True, safe_run_checks=False, **kw)
            found = list(reads)
            open(path).close()   # probe: the hook must see this one
        self.assertEqual(len(reads), len(found) + 1)
        reads = found
        self.assertTrue(state['returned'])
        return cascade, reads

    @unittest.skipIf(LIB is None, 'AnuVikar library not built')
    def test_no_python_read_after_anuvikar(self):
        cells = (8, 5, 4)
        X, L = lattice(cells)
        X, net = platelet(X, L, ROW_C, L / 2, (0, 0, 1), 6.0)
        self.assertGreater(net, 0)
        hcp_material = dict(structure='hcp', lat_param=P[0], lat_c=P[2], xyz_file_type='LAMMPS-XYZ',
                            xyz_column_start=2, is_ref=False)
        cubic = dict(xyz_file_type='LAMMPS-XYZ', xyz_column_start=2, is_ref=False)
        with tempfile.TemporaryDirectory() as d:
            hcp = os.path.join(d, 'hcp.dump')
            write_dump(hcp, X, L)
            hcp_cells = dict(n_cells_x=cells[0], n_cells_y=cells[1], n_cells_z=cells[2])
            for mode in ('auto', 'off'):
                c, reads = self.run_frame(hcp, hcp_material, row_assignment=mode, **hcp_cells)
                self.assertEqual(c['structure'], 'hcp')
                self.assertEqual(c['row_assignment']['mode'], mode)
                self.assertEqual(reads, [], mode)
                # runner's config: population audit on, still no read of the frame
                c, reads = self.run_frame(hcp, hcp_material, row_assignment=mode,
                                          ignore_boundary_defects=False, **hcp_cells)
                self.assertEqual(c['n_atoms_read'], len(X))
                self.assertEqual(c['hcp_population_audit']['status'], 'passed')
                self.assertEqual(c['hcp_population_audit']['atom_count'], len(X))
                self.assertEqual(reads, [], (mode, 'audit'))
            for structure, a, extra in (('fcc', 3.615, [[2.25, 2.0, 2.0]]), ('bcc', 3.165, [[2.25, 2.0, 2.0]])):
                path = os.path.join(d, structure + '.dump')
                cubic_dump(path, structure, a, 5, extra)
                for ibd in (True, False):
                    c, reads = self.run_frame(path, dict(cubic, structure=structure, lat_param=a),
                                              n_cells_x=5, n_cells_y=5, n_cells_z=5, ignore_boundary_defects=ibd)
                    self.assertEqual(c['structure'], structure)
                    self.assertEqual(c['n_atoms_read'], {'fcc': 4, 'bcc': 2}[structure] * 125 + 1)
                    self.assertEqual(reads, [], (structure, ibd))
                    # FCC exports field samples only.
                    self.assertNotIn('_fcc_frame_atoms', c)
                    self.assertNotIn('fcc_rim_atom_field', c)


if __name__ == '__main__':
    unittest.main()
