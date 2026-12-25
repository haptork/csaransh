"""Descriptive context must preserve extraction and reject misleading projections."""
import copy
import unittest
import numpy as np
from savi.hcp_complexes import annotate_hcp_components
from savi.cascade_to_json import export_cascade_for_threejs


def cascade(points,groups,kind='interstitial'):
    point_type=int(kind!='vacancy');coords=[];loops=[]
    for p in points:coords.append([*map(float,p),point_type,1,1,{},None,None,True,None,True,0,-1])
    for index,members in enumerate(groups):
        for i in members:coords[i][13]=index
        p=np.asarray(points)[members[:3]];curve=np.r_[p,p[:1]]
        loops.append(dict(loop_index=index,coord_indices=list(members),component_size=len(members),n_sia=len(members),
            is_significant=True,loop_type=kind,points=curve.tolist(),length=float(np.linalg.norm(np.diff(curve,axis=0),axis=1).sum())))
    return dict(structure='hcp',lat_param=1.,lat_c=1.6,box=[100.,100.,100.],coords=coords,loops={'1':loops},
        clusters={'1':list(range(len(points)))},cluster_sizes={'1':len(points) if point_type else -len(points)},
        n_sia=len(points) if point_type else 0,n_vac=0 if point_type else len(points))


def cage():
    points=[];groups=[];grid=np.array([(x,y) for x in [-6,-3,0,3,6] for y in [-6,-3,0,3,6]],float)
    for direction in range(3):
        for sign in [-1,1]:
            p=np.zeros((len(grid),3));p[:,direction]=sign*10;p[:,[i for i in range(3) if i!=direction]]=grid
            first=len(points);points.extend(p+50);groups.append(list(range(first,first+7)))
    groups.append(list(range(7,11)))
    return cascade(points,groups)


class HCPComplexTests(unittest.TestCase):
    def test_cage_context_reduces_only_weak_confidence_and_preserves_inventory(self):
        c=cage();before=copy.deepcopy(c);summary=annotate_hcp_components(c)[0]
        self.assertEqual(summary['topology'],'cage_like_3d_support')
        self.assertEqual(summary['raw_contours'],7);self.assertEqual(summary['context_significant_contours'],6)
        self.assertIsNone(summary['physical_loop_count']);self.assertFalse(summary['partial_branches_extracted'])
        self.assertEqual(c['coords'],before['coords']);self.assertEqual(c['clusters'],before['clusters'])
        for old,new in zip(before['loops']['1'],c['loops']['1']):
            for key,value in old.items():self.assertEqual(new[key],value)
        self.assertFalse(c['loops']['1'][-1]['context_is_significant'])
        self.assertTrue(c['loops']['1'][-1]['is_significant'])
        self.assertEqual(summary['surviving_members'],150)

    def test_two_sides_are_not_three_physical_loops(self):
        rng=np.random.default_rng(87);upper=np.array([(x,y,10) for x in range(-4,5,2) for y in range(-5,6,2)],float)
        lower1=np.array([(x,y,-10) for x in [-6,-4,-2] for y in [-4,-2,0,2,4]],float)
        lower2=lower1+[6,0,0];lower2[:,0]-=1
        points=np.r_[upper,lower1,lower2,rng.uniform(-8,8,(90,3))]+50
        c=cascade(points,[list(range(30)),list(range(30,45)),list(range(45,60))]);s=annotate_hcp_components(c)[0]
        self.assertEqual(s['topology'],'split_side_support');self.assertEqual(s['side_groups'],[[0],[1,2]])
        self.assertEqual(s['raw_contours'],3);self.assertIsNone(s['physical_loop_count'])

    def test_isolated_small_bundle_and_adjacent_components_keep_raw_significance(self):
        points=np.array([(x,y,0) for x in range(4) for y in range(2)],float)+50
        c=cascade(points,[list(range(5))]);s=annotate_hcp_components(c)[0]
        self.assertEqual(s['topology'],'borderline_small_bundle')
        self.assertEqual(s['context_significant_contours'],1);self.assertTrue(c['loops']['1'][0]['is_significant'])
        points=np.r_[points,points+[12,0,0]];c=cascade(points,[list(range(8)),list(range(8,16))]);before=copy.deepcopy(c['loops'])
        s=annotate_hcp_components(c)[0]
        self.assertEqual(s['topology'],'adjacent_components');self.assertEqual(c['loops'],before)

    def test_parallel_sheets_do_not_prove_partial_dissociation(self):
        grid=np.array([(x,y,0) for x in range(4) for y in range(4)],float)
        p=np.r_[grid,grid+[0,0,5]]+40;c=cascade(p,[list(range(16)),list(range(16,32))],kind='vacancy')
        s=annotate_hcp_components(c)[0]
        self.assertEqual(s['topology'],'paired_parallel_support_sheets')
        self.assertFalse(s['partial_branches_extracted']);self.assertEqual(c['n_vac'],32)
        self.assertTrue(all(x['is_significant'] for x in c['loops']['1']))

    def test_context_view_is_explicit_and_points_and_loops_agree(self):
        c=cage();annotate_hcp_components(c)
        raw=export_cascade_for_threejs(c);view=export_cascade_for_threejs(c,context_significance=True)
        self.assertTrue(raw['loops'][-1]['isSignificant']);self.assertFalse(view['loops'][-1]['isSignificant'])
        self.assertTrue(view['loops'][-1]['rawIsSignificant'])
        for i in range(7,11):
            self.assertTrue(raw['defects'][i]['isSignificant']);self.assertFalse(view['defects'][i]['isSignificant'])
        self.assertEqual(len(raw['loops']),len(view['loops']));self.assertEqual(len(raw['defects']),len(view['defects']))
        self.assertEqual(view['nSia'],150);self.assertEqual(view['confidenceView'],'hcp_context_v1')

    def test_annotation_is_idempotent_and_invariant_to_pbc_and_loop_order(self):
        c=cage();a=copy.deepcopy(annotate_hcp_components(c));once=copy.deepcopy(c);annotate_hcp_components(c);self.assertEqual(c,once)
        moved=cage();shift=np.array([47.,-31.,24.])
        for row in moved['coords']:row[:3]=((np.array(row[:3])+shift)%100).tolist()
        moved['loops']['1'].reverse();b=annotate_hcp_components(moved)
        for key in ['topology','raw_contours','context_significant_contours','surviving_members','residual_members','side_groups','contacts']:
            self.assertEqual(a[0][key],b[0][key])
        self.assertAlmostEqual(a[0]['nonplanarity'],b[0]['nonplanarity'])

    def test_cubic_data_and_a_single_coherent_component_are_untouched(self):
        for structure in ['bcc','fcc']:
            c=cage();c['structure']=structure;before=copy.deepcopy(c)
            self.assertIsNone(annotate_hcp_components(c));self.assertEqual(c,before)
        p=np.array([(x,y,0) for x in range(5) for y in range(5)],float)+50;c=cascade(p,[list(range(25))]);before=copy.deepcopy(c)
        self.assertEqual(annotate_hcp_components(c),[]);self.assertEqual(c,before)
