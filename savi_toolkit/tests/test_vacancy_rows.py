"""FCC vacancy lines: one for every close-packed row that lacks an atom, whatever the temperature
has done to the chain of empty sites and displaced atoms along it (``_build_vacancy_row_lines``)."""
import unittest

import numpy as np

from savi.venuFeat import _build_vacancy_row_lines, lineFeatsForCluster

A = 3.615
NN = A / np.sqrt(2)
B = np.array([1, 1, 0]) / np.sqrt(2)                 # the rows
U, W = np.array([1, -1, 0]) * A / 2, np.array([0, 0, 1]) * A     # the (110) platelet: a centred rectangle
CENTRE = np.array([40.0, 40.0, 40.0])


def platelet(radius=2):
    """Sites of one (110) layer within ``radius`` cells: where each row lacks its atom."""
    out = []
    for i in range(-2 * radius, 2 * radius + 1):
        for j in range(-radius, radius + 1):
            for shift in (np.zeros(3), (U + W) / 2):
                p = i * U + j * W + shift
                if np.linalg.norm(p) <= radius * A + 1e-9:
                    out.append(CENTRE + p)
    return np.unique(np.round(out, 6), axis=0)


class Rows:
    def __init__(self):
        self.rows = []

    def vacancy(self, p, surviving=True):
        self.rows.append([*map(float, p), 0, 1, int(surviving)])

    def atom(self, p):
        self.rows.append([*map(float, p), 1, 1, 0])

    def chain(self, site, first, pairs, lean=0.0):
        """A row through ``site`` whose empty sites start ``first`` spacings along it: ``pairs``
        displaced atoms, each midway between two empty sites (``lean`` moves them sideways)."""
        side = np.cross(B, [0, 0, 1.0])
        for k in range(pairs + 1):
            self.vacancy(site + (first + k) * NN * B, surviving=(k == 0))
        for k in range(pairs):
            self.atom(site + (first + k + 0.5) * NN * B + lean * side)

    def cascade(self):
        n = len(self.rows)
        return dict(structure='fcc', lat_param=A, box=[80.0] * 3, coords=[list(r) for r in self.rows],
                    clusters={'1': list(range(n))}, cluster_sizes={'1': -n},
                    eigen_features={'1': {'coords': [r[:3] for r in self.rows]}})


def row_keys(lines, cascade):
    """Where each line crosses the platelet plane, on the lattice of rows."""
    out = []
    for ln in lines:
        p = np.array(cascade['coords'][ln['mainPoints'][0][1]][:3]) - CENTRE
        p = p - (p @ B) * B
        out.append(tuple(np.rint(p / (A / 8)).astype(int)))
    return sorted(out)


class VacancyRows(unittest.TestCase):
    def test_every_row_that_lacks_an_atom_gives_one_line_along_it(self):
        r = Rows()
        sites = platelet()
        for s in sites:
            r.chain(s, 0, 1)
        c = r.cascade()
        lines, free = _build_vacancy_row_lines(c, '1')
        self.assertEqual((len(lines), free), (len(sites), []))
        for ln in lines:
            self.assertEqual((ln['defectCount'], ln['row_sites'], ln['row_atoms']), (1, 2, 1))
            self.assertAlmostEqual(abs(float(np.dot(ln['eq'].t, B))), 1.0, places=9)
            self.assertEqual(len(ln['mainPoints']), 1)
            self.assertTrue(ln['main_is_vacancy'])

    def test_temperature_moves_the_chains_and_not_the_rows(self):
        rng = np.random.default_rng(3)
        sites = platelet()
        cold, warm = Rows(), Rows()
        for s in sites:
            cold.chain(s, 0, 1)
            # the chain anywhere within four spacings, up to four atoms long, atoms off the row
            warm.chain(s, int(rng.integers(-4, 2)), int(rng.integers(1, 5)), lean=float(rng.uniform(-0.2, 0.2)))
            if rng.random() < 0.4:      # and an atom thrown out of its site further along: nothing lacking
                far = s + 9 * NN * B
                warm.vacancy(far, surviving=False)
                warm.atom(far + 0.45 * NN * B)
        c_cold, c_warm = cold.cascade(), warm.cascade()
        lines_cold, _ = _build_vacancy_row_lines(c_cold, '1')
        lines_warm, free = _build_vacancy_row_lines(c_warm, '1')
        self.assertEqual(len(lines_warm), len(sites))
        self.assertEqual(row_keys(lines_warm, c_warm), row_keys(lines_cold, c_cold))
        self.assertEqual(free, [])
        self.assertTrue(all(ln['defectCount'] == 1 for ln in lines_warm))

    def test_the_site_that_places_a_row_is_the_middle_of_its_chain(self):
        r = Rows()
        site = platelet()[0]
        r.chain(site, -2, 4)                       # empty sites at -2 ... 2: the middle one is the row's place
        c = r.cascade()
        (ln,), _ = _build_vacancy_row_lines(c, '1')
        np.testing.assert_allclose(c['coords'][ln['mainPoints'][0][1]][:3], site, atol=1e-9)
        self.assertEqual((ln['row_sites'], ln['row_atoms'], ln['defectCount']), (5, 4, 1))

    def test_a_lone_vacancy_takes_the_direction_of_the_rows_beside_it(self):
        r = Rows()
        sites = platelet()
        outer = np.linalg.norm(sites - CENTRE, axis=1) > 1.4 * A      # the closing is weak at the rim
        for s, lone in zip(sites, outer):
            if lone:
                r.vacancy(s)
            else:
                r.chain(s, 0, 1)
        r.vacancy(CENTRE + 30 * NN * B)                               # a vacancy away from every row
        c = r.cascade()
        lines, free = _build_vacancy_row_lines(c, '1')
        self.assertGreater(int(outer.sum()), 4)
        self.assertEqual(len(lines), len(sites))
        self.assertEqual(len(free), 1)
        np.testing.assert_allclose(c['coords'][free[0]][:3], CENTRE + 30 * NN * B)
        self.assertTrue(all(abs(float(np.dot(ln['eq'].t, B))) > 1 - 1e-9 for ln in lines))

    def test_a_few_rows_do_not_hand_their_direction_on(self):
        # A tetrahedron or a faulted sheet at temperature: one to three atoms stand between two
        # empty sites by chance. Their rows are lines; the vacancies beside them stay free.
        from savi.venuFeat import ROW_SEEDS
        sites = platelet()
        order = np.argsort(np.linalg.norm(sites - CENTRE, axis=1), kind='stable')
        for measured in (ROW_SEEDS - 1, ROW_SEEDS):
            r = Rows()
            for rank, k in enumerate(order):
                if rank < measured:
                    r.chain(sites[k], 0, 1)
                else:
                    r.vacancy(sites[k])
            lines, free = _build_vacancy_row_lines(r.cascade(), '1')
            if measured < ROW_SEEDS:
                self.assertEqual((len(lines), len(free)), (measured, len(sites) - measured))
            else:
                self.assertEqual((len(lines), free), (len(sites), []))

    def test_rows_of_another_direction_do_not_count_as_seeds(self):
        from savi.venuFeat import ROW_SEEDS
        r = Rows()
        sites = platelet()
        other = np.array([1, 0, 1]) / np.sqrt(2)
        for k, s in enumerate(sites):
            if k < ROW_SEEDS - 1:
                r.chain(s, 0, 1)
            elif k < 2 * (ROW_SEEDS - 1):                 # as many again, along another <110>
                r.vacancy(s + 20 * NN * B, surviving=True)
                r.vacancy(s + 20 * NN * B + NN * other, surviving=False)
                r.atom(s + 20 * NN * B + 0.5 * NN * other)
            else:
                r.vacancy(s)
        lines, free = _build_vacancy_row_lines(r.cascade(), '1')
        self.assertEqual(len(lines), 2 * (ROW_SEEDS - 1))
        self.assertEqual(len(free), len(sites) - 2 * (ROW_SEEDS - 1))

    def test_vacancies_alone_give_no_line(self):
        r = Rows()
        for s in platelet():
            r.vacancy(s)
        lines, free = _build_vacancy_row_lines(r.cascade(), '1')
        self.assertEqual((lines, len(free)), ([], len(platelet())))

    def test_an_atom_beside_a_row_does_not_join_two_rows(self):
        r = Rows()
        sites = platelet()
        for s in sites:
            r.chain(s, 0, 1)
        c = r.cascade()
        lines, _ = _build_vacancy_row_lines(c, '1')
        self.assertEqual(max(ln['row_sites'] for ln in lines), 2)     # 0.87 of a spacing to the next row's site

    def test_a_faulted_layer_makes_no_rows(self):
        # a Frank loop: a {111} layer of empty sites, and the atoms of the next layer fallen into
        # it, each in the middle of three empty sites (a/6<112> from them)
        r = Rows()
        n = np.array([1, 1, 1]) / np.sqrt(3)
        e1, e2 = np.array([1, -1, 0]) * A / 2, np.array([0, 1, -1]) * A / 2
        cells = [(i, j) for i in range(-3, 4) for j in range(-3, 4) if abs(i + j) <= 3]
        for i, j in cells:
            r.vacancy(CENTRE + i * e1 + j * e2)
        for i, j in cells[:-1]:
            if (i + 1, j) in cells and (i, j + 1) in cells:
                r.atom(CENTRE + i * e1 + j * e2 + (e1 + e2 * 2) / 3 + 0.05 * n)
        c = r.cascade()
        self.assertGreater(sum(row[3] for row in c['coords']), 10)
        lines, free = _build_vacancy_row_lines(c, '1')
        self.assertEqual(lines, [])
        self.assertEqual(len(free), len(cells))

    def test_the_cluster_stage_uses_the_rows_for_an_fcc_vacancy_cluster(self):
        r = Rows()
        sites = platelet()
        for s in sites:
            r.chain(s, 0, 1)
        c = r.cascade()
        c['co_defects'] = []
        data = lineFeatsForCluster(c, '1', {}, {})
        self.assertEqual(len(data['lines']), len(sites))
        self.assertEqual({ln['line_source'] for ln in data['lines']}, {'vac_triad'})
        self.assertEqual(data['pointsV'], [])


if __name__ == '__main__':
    unittest.main()
