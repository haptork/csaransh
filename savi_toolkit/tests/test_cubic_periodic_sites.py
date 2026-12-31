"""Periodic cubic frames: every lattice site is counted once, wherever the origin and the empty sites lie."""
import os, tempfile, unittest
from pathlib import Path
import numpy as np

BASIS = {'bcc': [[0, 0, 0], [.5, .5, .5]], 'fcc': [[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]}


def population(structure, origin, removed, a=3.1652, cells=(6, 6, 6)):
    """Surviving (interstitial, vacancy) counts and vacant coordinates of a crystal missing `removed` corners."""
    import savi
    grid = np.array(list(np.ndindex(*cells)))
    sites = np.concatenate([grid + b for b in BASIS[structure]]) * a
    box = np.array(cells) * a
    gone = [int(np.argmin(((sites - np.array(k) * box) ** 2).sum(1))) for k in removed]
    x = (np.delete(sites, gone, 0) + origin) % box
    with tempfile.TemporaryDirectory() as folder:
        frame = Path(folder) / 'frame.dump'
        with open(frame, 'w') as f:
            f.write('ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n%d\nITEM: BOX BOUNDS pp pp pp\n' % len(x))
            f.write(''.join('0.0 %.10f\n' % v for v in box) + 'ITEM: ATOMS id x y z\n')
            np.savetxt(f, np.c_[np.arange(1, len(x) + 1), x], fmt='%d %.6f %.6f %.6f')
        here = os.getcwd()
        try:
            c = savi.process_xyz(str(frame), output_dir=folder, visualize=False, run_ml_enrichment=False,
                                 safe_run_checks=False, ignore_boundary_defects=False, anuvikar_lib=os.environ.get('ANUVIKAR_LIB'),
                                 n_cells_x=cells[0], n_cells_y=cells[1], n_cells_z=cells[2],
                                 material=dict(structure=structure, lat_param=a, xyz_column_start=2, is_ref=False,
                                               xyz_file_type='LAMMPS-XYZ', substrate='W' if structure == 'bcc' else 'Cu'))
        finally:
            os.chdir(here)
    q = np.array([list(map(float, r[:6])) for r in c['coords']]).reshape(-1, 6)
    vacant = q[(q[:, 5] == 1) & (q[:, 3] == 0), :3]
    d = vacant - (sites[gone] + origin)[:, None] if len(vacant) else np.zeros((1, 1, 3))
    d -= box * np.round(d / box)
    return c['n_sia'], c['n_vac'], float(np.linalg.norm(d, axis=-1).min(-1).max()), c['population_audit']['status']


class CubicPeriodicSites(unittest.TestCase):
    def test_vacancies_on_the_periodic_corners_are_counted_and_placed(self):
        for structure in BASIS:
            for origin in ((0, 0, 0), (.0371, .0371, .0371), (.79, .83, .78)):
                for removed in ([(0, 0, 0)], [(1, 1, 1)], [(0, 0, 0), (1, 1, 1)]):
                    with self.subTest(structure=structure, origin=origin, removed=removed):
                        sia, vac, error, audit = population(structure, np.array(origin), removed)
                        self.assertEqual((sia, vac, audit), (0, len(removed), 'passed'))
                        self.assertLess(error, .01)                     # Å; one tenth of a cell before

    def test_origin_just_below_a_cell_edge_makes_no_vacant_face(self):
        for structure in BASIS:
            with self.subTest(structure=structure):
                self.assertEqual(population(structure, np.array([-.0004, .0004, 0]), [])[:2], (0, 0))


if __name__ == '__main__':
    unittest.main()
