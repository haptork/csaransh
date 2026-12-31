import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from savi.hcp_rim import _cut_volume, choose_rim, fit_rim_surface, pair_field_population, single_cut_coverage


class FullParentRim(unittest.TestCase):
    def setUp(self):
        x, y = np.mgrid[-6:7, -6:7]
        self.xy = np.c_[x.ravel(), y.ravel()][(x*x+y*y).ravel() <= 36]
        t = np.linspace(0, 2*np.pi, 41)
        self.rim = np.c_[6*np.cos(t), 6*np.sin(t), np.zeros_like(t)]
        self.normal = np.array([0.,0.,1.])

    def test_local_normals_follow_signed_bend(self):
        x,y = self.xy.T
        for sign in (-1,1):
            anchors = np.c_[x,y,sign*(x*x-y*y)/12]
            q,n,evidence = fit_rim_surface(self.rim,anchors,self.normal,1.)
            np.testing.assert_allclose(q[:,2], sign*(q[:,0]**2-q[:,1]**2)/12, atol=1e-12)
            np.testing.assert_allclose(q[0],q[-1])
            np.testing.assert_allclose((np.diff(q,axis=0)*n).sum(1),0,atol=1e-12)
            self.assertLess(evidence['heldout_surface_rms_A'],1e-6)

    def test_flat_tilt_and_parallel_populations(self):
        x,y=self.xy.T
        flat=np.c_[x,y,.3*x+.2*y+2]
        self.assertIsNone(fit_rim_surface(self.rim,flat,self.normal,1.))
        doubled=np.vstack([flat,flat+[0,0,3]])
        self.assertIsNone(fit_rim_surface(self.rim,doubled,self.normal,1.))

    def test_volume_uses_ordered_periodic_lift(self):
        q=np.array([[8,8,0],[12,8,0],[12,12,0],[8,12,0],[8,8,0]],float)
        box=np.array([10.,10.,10.]);b=np.array([0.,0.,2.])
        actual=_cut_volume([{'points':q%box}],b,1,2,box)
        self.assertAlmostEqual(actual['implied_atoms'],64/np.sqrt(3))
        self.assertEqual(actual['length_A'],16)
        q=np.array([[1,1,0],[4,1,0],[7,1,0],[1,1,0]])
        self.assertIsNone(_cut_volume([{'points':q}],b,1,2,box))

    def test_two_cuts_on_the_same_columns_and_hole(self):
        base=np.c_[self.xy,np.zeros(len(self.xy))]
        for anchors,expect in [(base,True),(np.vstack((base,base+[0,0,2])),False),
                               (base[np.linalg.norm(self.xy,axis=1)>2.5],False)]:
            lines=[dict(eq=SimpleNamespace(r=x,r2=x)) for x in anchors]
            data=single_cut_coverage(dict(lat_param=1.,box=[30]*3),dict(lines=lines),
                 dict(points=self.rim,rim_surface=dict(member_rows=len(lines))),dict(vector_A=[0,0,1.]))
            self.assertEqual(data['supported'],expect)

    def test_both_flat_hypotheses_fit_stays_unresolved(self):
        cascade=dict(lat_param=1.,lat_c=2.,box=[50]*3)
        budget=dict(family='<0001>',vector_A=[0,0,2.],population=260,
                    sheets=dict(implied_atoms=250,allowance_atoms=70))
        lp=dict(burgers_type='<0001>',points=self.rim)
        with patch('savi.hcp_rim._counted',return_value=[lp]):
            result=choose_rim(cascade,1,{},[lp],budget)
        self.assertEqual((result['decision'],result['reason']),('unresolved','both_fit'))

    def test_flat_basal_cut_with_every_row_displaced_once_is_one_loop(self):
        """A flat <a> platelet split into sheets of survivors: both volumes fit, and the rows decide. One
        displaced row on every lattice row of the footprint is one cut; a hole or a row displaced twice is not."""
        cascade = dict(lat_param=1., lat_c=2., box=[50]*3)
        rim = np.c_[np.zeros(len(self.rim)), self.rim[:, 0], self.rim[:, 1]]          # disc normal to x
        base = np.c_[np.zeros(len(self.xy)), self.xy]
        lp = dict(burgers_type='1/3<11-20>', points=rim)
        cases = [(base, ('parent', 'one_displaced_row_per_lattice_row')),
                 (base[np.linalg.norm(self.xy, axis=1) > 2.5], ('unresolved', 'both_fit')),
                 (np.vstack((base, base[:20] + [2., 0, 0])), ('unresolved', 'both_fit'))]
        for anchors, expect in cases:
            lines = dict(lines=[dict(eq=SimpleNamespace(r=x, r2=x)) for x in anchors])
            budget = dict(family='1/3<11-20>', vector_A=[1., 0, 0], population=130, member_votes=len(anchors),
                          members=len(anchors), sheets=dict(implied_atoms=125, allowance_atoms=60))
            with patch('savi.hcp_rim._counted', return_value=[lp]):
                result = choose_rim(cascade, 1, lines, [lp], budget)
            self.assertEqual((result['decision'], result['reason']), expect)
            self.assertEqual(result['single_cut']['supported'], expect[0] == 'parent')

    def _inclined(self, height, extra=()):
        """Rows of a c+a translation through a disc, 0.6 a apart: a lattice site and a surviving interstitial per row."""
        b = np.array([1., 0, 2.]); axis = b/np.linalg.norm(b)
        e = np.cross(axis, np.eye(3)[np.argmin(abs(axis))]); e /= np.linalg.norm(e)
        basis = np.array([e, np.cross(axis, e)])
        sites = .6*self.xy @ basis
        places = sites + np.outer([height(u, v)*np.linalg.norm(b) for u, v in self.xy], axis)
        for k, shift in extra:
            sites = np.vstack((sites, sites[k])); places = np.vstack((places, places[k] + shift*b))
        coords, lines = [], []
        for site, place in zip(sites, places):
            lines.append(dict(eq=SimpleNamespace(r=place, r2=place), points=[len(coords), len(coords)+1]))
            coords += [[*place, 1, 7, 1], [*site, 0, 7, 0]]
        rim = .6*self.rim[:, :2] @ basis
        cascade = dict(lat_param=1., lat_c=2., box=[80]*3, coords=coords, clusters={7: list(range(len(coords)))})
        return cascade, dict(lines=lines), rim, b

    def test_inclined_rows_displaced_once_on_one_surface_are_one_loop(self):
        """Sheets of a c+a loop that is turning on its glide cylinder: both volumes fit, and the rows decide.
        A step that neighbouring rows follow is one cut; a tear, or a second cut over part of the first, is not."""
        cases = [(lambda u, v: 0., (), True),
                 (lambda u, v: .5*u, (), True),                                   # a tilted or stepped surface
                 (lambda u, v: 0. if u < 0 else 5., (), False),                   # two cuts side by side, torn apart
                 (lambda u, v: 0., [(k, 3.) for k in range(0, 113, 3)], False)]   # a second cut over a third of the rows
        for height, extra, one in cases:
            cascade, lines, rim, b = self._inclined(height, extra)
            lp = dict(burgers_type='1/3<11-23>', points=rim)
            n = len(lines['lines'])
            budget = dict(family='1/3<11-23>', vector_A=b.tolist(), population=105, member_votes=n, members=n,
                          sheets=dict(implied_atoms=110, allowance_atoms=40))
            with patch('savi.hcp_rim._counted', return_value=[lp]):
                result = choose_rim(cascade, 7, lines, [lp], budget)
            self.assertEqual(result['decision'], 'parent' if one else 'unresolved')
            self.assertEqual(result['single_cut']['supported'], one)

    def test_neighbouring_sublattice_rows_are_not_one_row(self):
        """Rows of the two sublattices lie 0.29 a apart across <11-23>; their lattice sites keep them apart."""
        cascade, lines, rim, b = self._inclined(lambda u, v: 0.)
        axis = b/np.linalg.norm(b)
        second = []
        for k, line in enumerate(list(lines['lines'])):
            site = np.array(cascade['coords'][line['points'][1]][:3]) + .289*np.cross(axis, [0, 1., 0])/np.linalg.norm(np.cross(axis, [0, 1., 0]))
            place = site + 2*b                                         # its survivor stands two steps further on
            second.append(dict(eq=SimpleNamespace(r=place, r2=place), points=[len(cascade['coords']), len(cascade['coords'])+1]))
            cascade['coords'] += [[*place, 1, 7, 1], [*site, 0, 7, 0]]
        lines['lines'] += second
        cascade['clusters'][7] = list(range(len(cascade['coords'])))
        n = len(lines['lines'])
        budget = dict(family='1/3<11-23>', vector_A=b.tolist(), member_votes=n, members=n)
        data = single_cut_coverage(cascade, lines, dict(points=rim), budget, cid=7)
        self.assertEqual(data['rows_displaced_twice'], 0)
        self.assertFalse(data['repeated_column'])

    def test_pieces_named_by_one_pair_field_are_budgeted_as_one_cut(self):
        table = SimpleNamespace(parents={'<c+a>_0': [1., 0, 2.], '<c>': [0, 0, 2.]}, indices={'<c+a>_0': (2, -1, -1, 3), '<c>': (0, 0, 0, 1)},
                                burgers_type={'<c+a>_0': '1/3<11-23>', '<c>': '<0001>'})
        cascade = dict(lat_param=1., lat_c=2., box=[80]*3, cluster_sizes={7: 300})
        def piece(kind, n, sheet, parent='<c+a>_0', decisive=True, composite=False):
            lp = dict(burgers_type=kind, n_sia=n, sheet=dict(index=sheet), points=self.rim,
                      burgers_reading=dict(e1_parent=parent, e1_decisive=decisive))
            if composite: lp['composite'] = {}
            return lp
        steep, flat = piece('1/3<11-23>', 120, 0), piece('||#', 90, 1, composite=True)
        basal = dict(burgers_type='1/3<11-20>', n_sia=40, sheet=dict(index=1), points=self.rim)
        cases = [([steep, flat, basal], True),                                   # <a> rows beside are not asked of the cut
                 ([steep, flat, piece('undetermined', 60, 2, parent=None, decisive=False)], False),   # too much unnamed
                 ([steep, flat, piece('||#', 60, 2, decisive=False, composite=True)], True),         # named, though not decisively
                 ([steep, piece('||#', 90, 1, parent='<c>', composite=True)], False),                 # two parents
                 ([steep, piece('||#', 90, 0, composite=True)], False)]                               # one sheet only
        for loops, expect in cases:
            with patch('savi.hcp_rim._counted', return_value=loops):
                budget = pair_field_population(cascade, 7, dict(lines=[]), loops, table)
            self.assertEqual(budget is not None, expect)
        with patch('savi.hcp_rim._counted', return_value=[steep, flat, basal]):
            budget = pair_field_population(cascade, 7, dict(lines=[]), [steep, flat, basal], table)
        self.assertEqual((budget['basis'], budget['variant'], budget['pieces'], budget['pair_share']), ('pair_field', '<c+a>_0', 2, 1.0))

    def test_one_cut_by_pair_field_leaves_basal_contours_beside_it(self):
        """The pieces together imply twice the population and the one cut holds it: one loop. The interstitials
        of <a> contours beside the cut are not asked of it; another non-basal contour keeps the question open."""
        cascade = dict(lat_param=1., lat_c=2., box=[80]*3)
        whole = dict(burgers_type='1/3<11-23>', points=self.rim, n_sia=250)
        basal = dict(burgers_type='1/3<11-20>', points=self.rim, n_sia=30)
        other = dict(burgers_type='undetermined', points=self.rim, n_sia=30)
        implied = _cut_volume([whole], np.array([1., 0, 2.]), 1., 2., np.array([80.]*3))['implied_atoms']
        budget = dict(family='1/3<11-23>', vector_A=[1., 0, 2.], indices=None, population=int(implied)+30, basis='pair_field',
                      pair_share=1., sheets=dict(implied_atoms=2*implied, allowance_atoms=40))
        for trial, expect in [([whole, basal], ('parent', 'one_population_fits')), ([whole, other], ('unresolved', 'no_single_full_parent'))]:
            with patch('savi.hcp_rim._counted', return_value=trial):
                result = choose_rim(cascade, 7, {}, trial, budget)
            self.assertEqual((result['decision'], result['reason']), expect)
        self.assertEqual(result.get('beside'), None)

    def test_disputed_external_atom_ownership_keeps_topology_open(self):
        cascade = dict(lat_param=1., lat_c=2., box=[50]*3)
        budget = dict(family='<0001>', vector_A=[0,0,2.], population=260,
                      sheets=dict(implied_atoms=300, allowance_atoms=10, adopted_atoms=32))
        lp = dict(burgers_type='<0001>', points=self.rim)
        with patch('savi.hcp_rim._counted', return_value=[lp]):
            result = choose_rim(cascade, 1, {}, [lp], budget)
        self.assertEqual(result['reason'], 'depends_on_adopted_population')
        self.assertEqual(result['decision'], 'unresolved')

    def test_joined_facets_and_smooth_four_lobed_boundary(self):
        x, y = np.mgrid[-8:9, -8:9]
        disk = x*x+y*y <= 64
        x, y = x[disk], y[disk]
        radius = 8.
        rim = self.rim * (radius/6)
        fixtures = [
            ('two_planes_shared_crease', 2.5*np.abs(x)),
            ('quartic_row_surface', 4*(x**4-6*x*x*y*y+y**4)/radius**4),
        ]
        for expected, heights in fixtures:
            with self.subTest(model=expected):
                curve, normals, result = fit_rim_surface(rim, np.c_[x,y,heights], self.normal, 1.)
                self.assertEqual(result['model'], expected)
                np.testing.assert_allclose(curve[0], curve[-1])
                self.assertEqual(len(normals), len(curve)-1)
                self.assertLess(result['heldout_surface_rms_A'], 1e-6)
                if expected == 'two_planes_shared_crease':
                    np.testing.assert_allclose(curve[:,2], 2.5*abs(curve[:,0]), atol=1e-6)
                    self.assertLessEqual(len(np.unique(normals.round(6),axis=0)), 2)

    def test_axial_column_multiplicity_distinguishes_one_cut_from_two(self):
        from savi.hcp_rim import _axial_columns
        period = np.array([1., np.sqrt(3)])
        cells = np.mgrid[0:26,0:16].reshape(2,-1).T
        offsets = np.array([[0,0],[.5,1/6],[.5,.5],[0,2/3]])
        xy = ((cells[:,None,:]+offsets)*period).reshape(-1,2)
        xy = xy[np.linalg.norm(xy-[12,12],axis=1) <= 5.]
        atoms = np.c_[xy, np.full(len(xy),12.)]
        rim = {'points': self.rim*(5/6)+np.array([12.,12.,12.])}
        lines = {'lines': [dict(eq=SimpleNamespace(r=p,r2=p)) for p in atoms]}
        for copies in (1,2):
            coords = [[*p,1,1,1] for _ in range(copies) for p in atoms]
            # A displaced atom and its reference site cancel on their common column.
            coords += [[*atoms[0],0,0,0], [*(atoms[0]+[0.,0.,.3]),1,0,0]]
            frame = dict(lat_param=1.,box=[30.,30*np.sqrt(3),30.],origin=[0.,0.,0.],
                         co_defects=[3],coords=coords)
            budget = dict(vector_A=[0.,0.,1.6],member_votes=len(atoms),members=len(atoms),
                          population=copies*len(atoms))
            result = _axial_columns(frame,1,lines,rim,[rim,rim],budget)
            self.assertEqual(result['supported'], copies == 1)
            self.assertGreaterEqual(result['overlapping_interior_columns'],8)
            self.assertEqual(result['overlap_with_multiple_extras'],
                             0 if copies==1 else result['overlapping_interior_columns'])
            # A dominant axial vote can resolve a nested outline locally. Double
            # occupancy inside it must still preserve the competing sheet model.
            mixed = dict(budget, member_votes=int(.95*len(atoms)))
            nested = {'points': self.rim*.4+np.array([12.,12.,12.])}
            local = _axial_columns(frame, 1, lines, rim, [rim, nested], mixed)
            self.assertEqual(local['supported'], copies == 1)
            if copies == 1:
                self.assertEqual(local['reason'], 'nested_axial_single_occupancy')
                self.assertGreaterEqual(local['nested_single_columns'], 8)
                # A locally uncertain registration suspends this decision even
                # when net charge and the global volume are identical.
                centre_atom = atoms[np.argmin(np.linalg.norm(atoms[:, :2] - [12, 12], axis=1))]
                displaced = [*centre_atom, 1, 1, 0]
                displaced[0] += .28
                noisy = dict(frame, coords=coords + [[*centre_atom, 0, 1, 0], displaced])
                self.assertFalse(_axial_columns(noisy, 1, lines, rim, [rim, nested], mixed)['supported'])
        # Two adjacent non-overlapping projected sheets have no multiplicity evidence.
        q = self.rim*(1/6)
        self.assertIsNone(_axial_columns(frame,1,lines,rim,
            [{'points': q+[10,12,12]}, {'points': q+[14,12,12]}],budget))


class FullTranslations(unittest.TestCase):
    def test_basal_a_translations_join_the_c_and_ca_parents(self):
        """A loop of <a> rows must be testable as one continuous cut, like c and c+a."""
        from savi.hcp_rim import _full_translations
        a, c = 3.232, 5.149
        basal = [a * np.array([np.cos(k * np.pi / 3), np.sin(k * np.pi / 3), 0.0]) for k in range(6)]
        idx = [(2, -1, -1, 3), (1, 1, -2, 3), (-1, 2, -1, 3), (-2, 1, 1, 3), (-1, -1, 2, 3), (1, -2, 1, 3)]
        parents = {'<c>': np.array([0, 0, c])}
        indices = {'<c>': (0, 0, 0, 1)}
        types = {'<c>': '<0001>'}
        for k in range(6):
            parents[f'<c+a>_{k}'], indices[f'<c+a>_{k}'], types[f'<c+a>_{k}'] = basal[k] + [0, 0, c], idx[k], '1/3<11-23>'
        table = SimpleNamespace(parents=parents, indices=indices, burgers_type=types)
        vectors, four, kinds = _full_translations(table)
        added = [k for k in vectors if k.startswith('<a>')]
        self.assertEqual(len(added), 3)                       # +a and -a are one translation
        for k in added:
            self.assertEqual(kinds[k], '1/3<11-20>')
            self.assertEqual(four[k][3], 0)
            self.assertAlmostEqual(float(np.linalg.norm(vectors[k])), a, places=6)
            self.assertAlmostEqual(float(vectors[k][2]), 0.0, places=9)
        self.assertEqual(set(vectors) - set(added), set(parents))
