"""Step 4: bond-class estimate (E3), label decision, closure record, resultant-group coherence."""
import unittest
import numpy as np
from shapely.geometry import MultiPoint

from savi.parent_directions import hcp_table
from savi.composite_caps import (bond_class_estimate, burgers_reading, resultant_group_coherence,
                                 TRANSFORMED_LABEL, T_C_MAX, T_CA_MIN, MIN_NONBASAL, lattice_a)

A, C = 3.2340552785223102, 5.16765012726139


def pairs_along(table, parent, n=200):
    """A pair-field record whose resultant is exactly ``parent``."""
    from savi.composite_caps import pair_resultant
    return pair_resultant(np.tile(table.unit(parent) * 1.5, (n, 1)), table)


class BondClassEstimate(unittest.TestCase):
    def setUp(self):
        self.t = hcp_table(A, C)

    def test_lattice_a(self):
        self.assertAlmostEqual(lattice_a(self.t), A, places=9)

    def test_adjacent_half_steps_give_c_plus_a(self):
        e = bond_class_estimate(['<20-23>_1', '<20-23>_6'] * 20, self.t, A)
        self.assertEqual(e['nearest_parent'], '<c+a>_0')
        self.assertAlmostEqual(e['t_over_a'], 1.0, places=6)
        self.assertAlmostEqual(e['theta_deg'], np.degrees(np.arctan(A / C)), places=4)
        self.assertAlmostEqual(e['sigma_t_over_a'], 0.0, places=9)

    def test_opposite_half_steps_give_c(self):
        e = bond_class_estimate(['<20-23>_1', '<20-23>_4'] * 20, self.t, A)
        self.assertEqual(e['nearest_parent'], '<c>')
        self.assertAlmostEqual(e['t_over_a'], 0.0, places=9)

    def test_unequal_class_counts_do_not_tilt(self):
        # 3:1 class imbalance: the resultant of axes would tilt, E3 stays on c+a_0
        e = bond_class_estimate(['<20-23>_1'] * 30 + ['<20-23>_6'] * 10, self.t, A)
        self.assertAlmostEqual(e['t_over_a'], 1.0, places=6)
        self.assertAlmostEqual(e['class_imbalance'], 0.5)

    def test_straight_readings_count_in_both_classes(self):
        e = bond_class_estimate(['<c>'] * 12, self.t, A)
        self.assertAlmostEqual(e['t_over_a'], 0.0, places=9)
        e = bond_class_estimate(['<c+a>_0'] * 12, self.t, A)
        self.assertEqual(e['nearest_parent'], '<c+a>_0')

    def test_mixed_variants_have_finite_sigma(self):
        names = ['<20-23>_1', '<20-23>_2', '<20-23>_4', '<20-23>_6', '<20-23>_3'] * 8
        e = bond_class_estimate(names, self.t, A)
        self.assertGreater(e['sigma_t_over_a'], 0.0)
        self.assertTrue(T_C_MAX < e['t_over_a'] < T_CA_MIN or e['t_over_a'] <= T_C_MAX)

    def test_too_few(self):
        self.assertIsNone(bond_class_estimate(['<20-23>_1', None], self.t, A))


class LabelDecision(unittest.TestCase):
    def setUp(self):
        self.t = hcp_table(A, C)

    def read(self, names, pair_parent):
        e3 = bond_class_estimate(names, self.t, A)
        return burgers_reading(pairs_along(self.t, pair_parent), e3, len(names), len(names), self.t)

    def test_standard_c_plus_a_when_both_agree(self):
        r = self.read(['<20-23>_1', '<20-23>_6'] * 20, '<c+a>_0')
        self.assertEqual((r['kind'], r['label']), ('standard', '<c+a>_0'))

    def test_standard_c_when_both_agree(self):
        r = self.read(['<20-23>_1', '<20-23>_4'] * 20, '<c>')
        self.assertEqual((r['kind'], r['label']), ('standard', '<c>'))

    def test_standard_family_confidence_requires_a_decisive_pair_field(self):
        from savi.composite_caps import apply_reading

        for family, variants in [('<c>', [1, 4]), ('<c+a>_0', [1, 6])]:
            names = [f'<20-23>_{i}' for i in variants] * 20
            e3 = bond_class_estimate(names, self.t, A)
            for n, expected in [(1, 'medium'), (200, 'high')]:
                with self.subTest(family=family, n=n):
                    pairs = pairs_along(self.t, family, n=n)
                    reading = burgers_reading(pairs, e3, len(names), len(names), self.t)
                    self.assertEqual(reading['kind'], 'standard')
                    self.assertEqual(reading['e1_decisive'], pairs['decisive'])
                    self.assertEqual(apply_reading(reading, None, None, None),
                                     (family, 'pair_field+bond_classes', expected))

    def test_estimators_disagree_is_transformed(self):
        r = self.read(['<20-23>_1', '<20-23>_6'] * 20, '<c>')
        self.assertEqual((r['kind'], r['label']), ('transformed', '<c>'))

    def test_intermediate_in_plane_content_is_transformed(self):
        # one class h_1, the other an even mix of h_6 and h_4: |t|/a = 0.5
        names = ['<20-23>_1'] * 20 + ['<20-23>_6', '<20-23>_4'] * 10
        e3 = bond_class_estimate(names, self.t, A)
        self.assertTrue(T_C_MAX < e3['t_over_a'] < T_CA_MIN)
        r = burgers_reading(pairs_along(self.t, e3['nearest_parent']), e3, len(names), len(names), self.t)
        self.assertEqual(r['kind'], 'transformed')
        self.assertEqual(TRANSFORMED_LABEL, '||#')

    def test_no_pair_field_is_not_standard(self):
        e3 = bond_class_estimate(['<20-23>_1', '<20-23>_6'] * 20, self.t, A)
        r = burgers_reading({'n_pairs': 0}, e3, 40, 40, self.t)
        self.assertEqual(r['kind'], 'transformed')

    def test_few_or_minority_non_basal_is_undetermined(self):
        names = ['<20-23>_1', '<20-23>_6'] * ((MIN_NONBASAL - 1) // 2)
        r = self.read(names, '<c+a>_0')
        self.assertEqual(r['kind'], 'undetermined')
        e3 = bond_class_estimate(['<20-23>_1', '<20-23>_6'] * 10, self.t, A)
        r = burgers_reading(pairs_along(self.t, '<c+a>_0'), e3, 20, 50, self.t)
        self.assertEqual(r['kind'], 'undetermined')


class MembersDecide(unittest.TestCase):
    """A bundle of rows along one parent with a few half-step exceptions is that parent's loop.

    The cases are the signatures of the Zr (Zhou) and Ti contours of 8 December 2026: five c+a rows and one
    half-step; nine c+a rows, two half-steps and a pair field of three pairs that names the neighbouring c+a."""

    def setUp(self):
        self.t = hcp_table(A, C)

    def read(self, names, pairs, n_members=None):
        from savi.composite_caps import resultant_margin
        e3 = bond_class_estimate(names, self.t, A)
        return burgers_reading(pairs, e3, len(names), n_members or len(names), self.t,
                               triad=resultant_margin(self.t, names))

    def test_small_bundle_with_one_exception_is_its_parent(self):
        from savi.composite_caps import apply_reading
        r = self.read(['<c+a>_4'] * 5 + ['<20-23>_5'], {'n_pairs': 0})
        self.assertEqual((r['kind'], r['label'], r['basis']), ('standard', '<c+a>_4', 'member_readings'))
        self.assertTrue(r['members_decide'])
        self.assertEqual(apply_reading(r, None, None, None), ('<c+a>_4', 'dumbbell_axes+bond_classes', 'low'))

    def test_pair_field_of_a_few_pairs_does_not_override_the_members(self):
        from savi.composite_caps import apply_reading
        names = ['<c+a>_2'] * 9 + ['<20-23>_3'] * 2
        weak = pairs_along(self.t, '<c+a>_3', n=3)
        self.assertFalse(weak['decisive'])
        r = self.read(names, weak)
        self.assertEqual((r['kind'], r['label'], r['basis']), ('standard', '<c+a>_2', 'member_readings'))
        self.assertEqual(apply_reading(r, None, None, None), ('<c+a>_2', 'dumbbell_axes+bond_classes', 'medium'))

    def test_decisive_contrary_pair_field_overrides_the_members(self):
        names = ['<c+a>_2'] * 9 + ['<20-23>_3'] * 2
        strong = pairs_along(self.t, '<c>')
        self.assertTrue(strong['decisive'])
        self.assertEqual(self.read(names, strong)['kind'], 'transformed')
        # below the member minimum the same contradiction leaves the contour without a family
        self.assertEqual(self.read(['<c+a>_2'] * 5 + ['<20-23>_3'], strong)['kind'], 'undetermined')

    def test_agreeing_pair_field_keeps_the_stronger_basis(self):
        r = self.read(['<c+a>_2'] * 9 + ['<20-23>_3'] * 2, pairs_along(self.t, '<c+a>_2'))
        self.assertEqual((r['kind'], r['basis']), ('standard', 'pair_field+bond_classes'))

    def test_half_steps_do_not_decide(self):
        # all members are half-steps: nothing reads the parent itself, whatever the resultant says
        small = self.read(['<20-23>_1', '<20-23>_6'] * 4, {'n_pairs': 0})
        self.assertEqual((small['kind'], small['members_decide']), ('undetermined', False))
        large = self.read(['<20-23>_1', '<20-23>_6'] * 20, {'n_pairs': 0})
        self.assertEqual((large['kind'], large['members_decide']), ('transformed', False))

    def test_minority_of_direct_readings_does_not_decide(self):
        # three of six read the parent itself: below two-thirds
        r = self.read(['<c+a>_0'] * 3 + ['<20-23>_1', '<20-23>_6', '<20-23>_1'], {'n_pairs': 0})
        self.assertEqual((r['kind'], r['members_decide']), ('undetermined', False))

    def test_scattered_parents_do_not_decide(self):
        r = self.read(['<c+a>_0'] * 4 + ['<c+a>_2'] * 2 + ['<c+a>_4'] * 2, {'n_pairs': 0})
        self.assertEqual((r['kind'], r['members_decide']), ('undetermined', False))

    def test_minority_non_basal_stays_undetermined(self):
        r = self.read(['<c+a>_4'] * 5 + ['<20-23>_5'], {'n_pairs': 0}, n_members=20)
        self.assertEqual(r['kind'], 'undetermined')

    def test_without_the_member_resultant_the_rule_is_the_old_one(self):
        names = ['<c+a>_4'] * 5 + ['<20-23>_5']
        e3 = bond_class_estimate(names, self.t, A)
        self.assertEqual(burgers_reading({'n_pairs': 0}, e3, 6, 6, self.t)['kind'], 'undetermined')


class Annotation(unittest.TestCase):
    """Wording on a contour that keeps no family; the family and every count stay as they are."""

    def setUp(self):
        self.t = hcp_table(A, C)

    def loop(self, names, pairs, label):
        from savi.composite_caps import resultant_margin
        e3 = bond_class_estimate(names, self.t, A)
        rd = burgers_reading(pairs, e3, len(names), len(names), self.t, triad=resultant_margin(self.t, names))
        return dict(burgers_reading=rd, burgers_type=label)

    def test_half_step_bundle_pointing_to_c_plus_a_is_tentative(self):
        from savi.composite_caps import reading_annotation, UNDETERMINED_LABEL
        a = reading_annotation(self.loop(['<20-23>_1', '<20-23>_6'] * 4, {'n_pairs': 0}, UNDETERMINED_LABEL))
        self.assertEqual((a['status'], a['family'], a['nearest_parent']), ('tentative_ca', 'c+a', '<c+a>_0'))
        self.assertEqual((a['direct_members'], a['half_step_members'], a['nonbasal_members']), (0, 8, 8))

    def test_half_step_bundle_pointing_to_c_is_tentative_c(self):
        from savi.composite_caps import reading_annotation, UNDETERMINED_LABEL
        a = reading_annotation(self.loop(['<20-23>_1', '<20-23>_4'] * 4, {'n_pairs': 0}, UNDETERMINED_LABEL))
        self.assertEqual((a['status'], a['family']), ('tentative_c', 'c'))

    def test_composite_between_the_levels_names_its_side(self):
        from savi.composite_caps import reading_annotation
        names = ['<20-23>_1'] * 20 + ['<20-23>_6', '<20-23>_4'] * 10        # |t|/a = 0.5
        e3 = bond_class_estimate(names, self.t, A)
        a = reading_annotation(self.loop(names, pairs_along(self.t, e3['nearest_parent']), TRANSFORMED_LABEL))
        self.assertEqual(a['status'], 'c_dominated_composite' if e3['nearest_parent'] == '<c>' else 'ca_dominated_composite')
        self.assertAlmostEqual(a['in_plane_over_a'], 0.5, places=3)

    def test_one_half_step_variant_in_the_majority_is_a_tentative_partial(self):
        # the Ti (ADP) vacancy contour: three lines read one half-step, one its neighbour
        from savi.composite_caps import reading_annotation, UNDETERMINED_LABEL
        a = reading_annotation(self.loop(['<20-23>_3'] * 3 + ['<20-23>_4'], {'n_pairs': 0}, UNDETERMINED_LABEL))
        self.assertEqual((a['status'], a['family'], a['read_as']), ('tentative_half_step', 'c/2+p', '<20-23>_3'))
        self.assertIn('3 of 4', a['reason'])

    def test_composite_whose_estimators_name_c_and_c_plus_a(self):
        from savi.composite_caps import reading_annotation
        a = reading_annotation(self.loop(['<20-23>_1', '<20-23>_6'] * 20, pairs_along(self.t, '<c>'), TRANSFORMED_LABEL))
        self.assertEqual((a['status'], a['family'], a['pair_parent'], a['nearest_parent']),
                         ('c_ca_composite', 'c and c+a', '<c>', '<c+a>_0'))

    def test_composite_whose_estimators_name_two_c_plus_a_directions(self):
        from savi.composite_caps import reading_annotation
        a = reading_annotation(self.loop(['<20-23>_1', '<20-23>_6'] * 20, pairs_along(self.t, '<c+a>_1'), TRANSFORMED_LABEL))
        self.assertEqual((a['status'], a['pair_parent'], a['nearest_parent']), ('two_ca_composite', '<c+a>_1', '<c+a>_0'))

    def test_composite_without_a_pair_field_reports_the_member_estimate(self):
        from savi.composite_caps import reading_annotation
        ann = reading_annotation(self.loop(['<20-23>_1', '<20-23>_6'] * 20, {'n_pairs': 0}, TRANSFORMED_LABEL))
        self.assertEqual((ann['status'], ann['pair_count']), ('member_field_only', 0))

    def test_split_direction_votes_report_both_estimators(self):
        from savi.composite_caps import reading_annotation
        names = ['<20-23>_1'] * 3 + ['<20-23>_2'] * 3 + ['<20-23>_3', '<20-23>_5', '<20-23>_6']
        loop = self.loop(names, pairs_along(self.t, '<c>'), 'undetermined')
        ann = reading_annotation(loop)
        self.assertEqual((ann['status'], ann['pair_parent']), ('member_direction_distribution', '<c>'))
        self.assertIn('° from', ann['reason'])
        self.assertEqual(ann['half_step_members'], 9)
        del loop['burgers_reading']['kind']
        self.assertEqual(reading_annotation(loop), ann)
        self.assertEqual(reading_annotation({'burgers_type': 'undetermined'})['status'], 'insufficient_direction_samples')

    def test_half_step_composite_keeps_its_own_name(self):
        from savi.composite_caps import annotate_readings
        lp = dict(self.loop(['<20-23>_1', '<20-23>_6'] * 20, pairs_along(self.t, '<c>'), TRANSFORMED_LABEL),
                  burgers_name='c/2+p, one layer, half-step domains')
        annotate_readings(dict(loops={'1': [lp]}))
        self.assertNotIn('burgers_annotation', lp)

    def test_annotation_is_written_only_on_contours_without_a_family(self):
        from savi.composite_caps import annotate_readings, UNDETERMINED_LABEL
        tentative = self.loop(['<20-23>_1', '<20-23>_6'] * 4, {'n_pairs': 0}, UNDETERMINED_LABEL)
        assigned = dict(self.loop(['<20-23>_1', '<20-23>_6'] * 4, {'n_pairs': 0}, '<c+a>'), burgers_annotation=dict(status='tentative_ca'))
        child = dict(self.loop(['<20-23>_1', '<20-23>_6'] * 4, {'n_pairs': 0}, UNDETERMINED_LABEL), composite_child=True)
        partial = dict(burgers_type=UNDETERMINED_LABEL, burgers_annotation=dict(status='partial_outside_mode'))
        cascade = dict(loops={'1': [tentative, assigned, child, partial]})
        annotate_readings(cascade); annotate_readings(cascade)
        self.assertEqual(tentative['burgers_annotation']['status'], 'tentative_ca')
        self.assertNotIn('burgers_annotation', assigned)
        self.assertNotIn('burgers_annotation', child)
        self.assertEqual(partial['burgers_annotation']['status'], 'partial_outside_mode')


class ClosureAndPlane(unittest.TestCase):
    """Content closure A|b.n|/(N Omega) and why it cannot choose the plane."""

    def disc(self, radius):
        a1, a2 = np.array([A, 0, 0]), np.array([A / 2, A * np.sqrt(3) / 2, 0])
        n = int(radius / A) + 2
        P = [i * a1 + j * a2 for i in range(-n, n + 1) for j in range(-n, n + 1)]
        return np.array([p for p in P if np.linalg.norm(p) <= radius])

    def shadow(self, P, b, n):
        n = n / np.linalg.norm(n)
        Q = P - np.outer((P @ n) / (b @ n), b)
        e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        return MultiPoint([tuple(x) for x in np.c_[Q @ e1, Q @ e2]]).convex_hull.area

    def test_projection_along_b_makes_content_plane_independent(self):
        t = hcp_table(A, C)
        D = self.disc(20.0)
        P = np.vstack([D + [0, 0, 3.0], D - [0, 0, 3.0]])     # two sheets
        b = np.asarray(t.parents['<c>'], float)
        bu = b / np.linalg.norm(b)
        content = []
        for name in ('Basal', 'Pyr_I'):
            n = np.array([0, 0, 1.0]) if name == 'Basal' else np.array([0.0, np.sin(np.radians(61.5)), np.cos(np.radians(61.5))])
            content.append(self.shadow(P, bu, n) * abs(b @ n))
        self.assertAlmostEqual(content[0], content[1], delta=1e-6 * content[0])

    def test_closure_of_two_inserted_layers_is_one(self):
        from savi.interface import _record_reading
        t = hcp_table(A, C)
        D = self.disc(20.0)
        area = MultiPoint([tuple(p[:2]) for p in D]).convex_hull.area
        N = int(round(2 * area / (np.sqrt(3) / 2 * A * A)))       # two basal layers over the area
        lp = dict(projection=dict(normal=[0, 0, 1.0]), parent_resultant=dict(label='<c>'),
                  component_size=N, hull_area=area)
        _record_reading(lp, dict(kind='transformed'), [], t, None, None)
        self.assertAlmostEqual(lp['burgers_reading']['closure'], 1.0, delta=0.02)
        self.assertEqual(lp['burgers_type'], TRANSFORMED_LABEL)


class ResultantCoherence(unittest.TestCase):
    """V05: a site-contiguous scatter of unrelated non-basal readings is not a loop.

    A 'resultant' group needs a nucleus: rows of one translation joined as
    neighbours, at least MIN_SIZE_FOR_LOOP (4) of them."""

    def comps(self, names, P, dist):
        t = hcp_table(A, C)
        shared = t.shared_parent_edges(names, P, [0, 0, 0], dist)
        strict = [(i, j) for i in range(len(P)) for j in range(i + 1, len(P))
                  if names[i] == names[j] and np.linalg.norm(np.cross(P[i] - P[j], t.unit(names[i]))) < dist]
        return t.parent_components(names, strict, shared, 4)

    def test_scatter_of_straight_c_plus_a_azimuths_is_rejected(self):
        P = np.array([[0, 0, 0], [3.2, 0, 0], [0, 3.2, 0], [3.2, 3.2, 0], [1.6, 6.4, 2.6], [4.8, 6.4, 2.6]])
        names = ['<c+a>_1', '<c+a>_3', '<c+a>_5', '<c+a>_1', '<20-23>_5', '<c+a>_3']
        ok, rec = resultant_group_coherence(range(6), self.comps(names, P, 1.5 * 3.18), 4)
        self.assertFalse(ok)
        self.assertLess(rec['largest_one_parent_component'], 4)

    def test_sheet_of_half_steps_about_c_is_kept(self):
        a1, a2 = np.array([A, 0, 0]), np.array([A / 2, A * np.sqrt(3) / 2, 0])
        P = np.array([i * a1 + j * a2 for i in range(5) for j in range(5)])
        names = ['<20-23>_1', '<20-23>_4', '<20-23>_2', '<20-23>_5'] * 6 + ['<20-23>_1']
        ok, rec = resultant_group_coherence(range(len(P)), self.comps(names, P, 1.5 * 3.18), 4)
        self.assertTrue(ok, rec)

    def test_nucleus_plus_scatter_is_kept(self):
        # a 3x3 sheet about c (nucleus) plus scattered straight c+a readings around it
        a1, a2 = np.array([A, 0, 0]), np.array([A / 2, A * np.sqrt(3) / 2, 0])
        P = [i * a1 + j * a2 for i in range(3) for j in range(3)]
        names = ['<20-23>_1', '<20-23>_4'] * 4 + ['<20-23>_1']
        P += [np.array([12.0, 0, 3.0]), np.array([0, 12.0, -3.0]), np.array([12.0, 12.0, 0])]
        names += ['<c+a>_1', '<c+a>_3', '<c+a>_5']
        ok, rec = resultant_group_coherence(range(len(P)), self.comps(names, np.array(P), 1.5 * 3.18), 4)
        self.assertTrue(ok, rec)
        self.assertEqual(rec['largest_one_parent_component'], 9)


if __name__ == '__main__':
    unittest.main()
