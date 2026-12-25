import copy
import unittest
import numpy as np
from savi.hcp_domain_graph import build_hcp_domain_graph


def fixture(points, vectors, clusters=None, box=100.):
    coords=[]; ends=[]
    for index,(p,v) in enumerate(zip(points,vectors)):
        label=1 if clusters is None else clusters[index]
        p=np.asarray(p,float);v=np.asarray(v,float)
        coords.extend([[*(p-v/2),0,label,0], [*(p-v),1,label,0], [*p,1,label,1]])
        ends.append(len(coords))
    return dict(structure='hcp',lat_param=1.,box=[box]*3,coords=coords,co_defects=ends)


class DomainGraphTests(unittest.TestCase):
    def test_square_has_actual_contacts_and_closed_graph_boundary(self):
        c=fixture([(10,10,10),(11,10,10),(10,11,10),(11,11,10)], [(0,0,1)]*4)
        before=copy.deepcopy(c);g=build_hcp_domain_graph(c);self.assertEqual(before,c)
        self.assertEqual(len(g['units']),4);self.assertEqual(len(g['edges']),6)
        self.assertEqual(len(g['components']),1)
        # Complete graph on a square is non-manifold; no invented perimeter.
        self.assertIsNone(g['patches'][0]['boundary_edges'])
        self.assertEqual(g['uncovered_sia_indices'],[])

    def test_directions_cluster_and_distance_prevent_merging(self):
        c=fixture([(10,10,10),(11,10,10),(10,11,10),(20,10,10)],
                  [(0,0,1),(0,0,-1),(1,0,0),(0,0,1)], [1,1,1,1])
        g=build_hcp_domain_graph(c)
        self.assertEqual([e['coord_indices'] for e in g['edges']],[[2,5]])
        self.assertEqual(sorted(len(x['coord_indices']) for x in g['components']),[1,1,2])
        self.assertEqual(g['patches'],[])
        c['coords'][5][4]=2;g=build_hcp_domain_graph(c);self.assertEqual(g['edges'],[])

    def test_periodic_contacts_and_pair_displacement(self):
        c=fixture([(99.5,2,2),(0.5,2,2)],[(0,0,1),(0,0,-1)])
        g=build_hcp_domain_graph(c);self.assertEqual(len(g['edges']),1)
        self.assertAlmostEqual(g['edges'][0]['distance'],1.)
        shifted=copy.deepcopy(c)
        for r in shifted['coords']:r[:3]=((np.asarray(r[:3])+[4,20,30])%100).tolist()
        h=build_hcp_domain_graph(shifted)
        self.assertEqual(g['edges'][0]['coord_indices'],h['edges'][0]['coord_indices'])
        self.assertAlmostEqual(g['edges'][0]['distance'],h['edges'][0]['distance'])

    def test_missing_invalid_and_vacancy_are_not_invented(self):
        c=fixture([(10,10,10),(11,10,10)], [(0,0,0),(0,0,1)])
        c['coords'].append([5,5,5,0,1,1]);g=build_hcp_domain_graph(c)
        self.assertEqual(g['uncovered_sia_indices'],[2]);self.assertEqual(g['vacancy_indices'],[6])
        self.assertEqual(len(g['units']),1);self.assertEqual(g['patches'],[])
        c['co_defects']=[];g=build_hcp_domain_graph(c)
        self.assertEqual(g['uncovered_sia_indices'],[2,5]);self.assertEqual(g['units'],[])
        c['structure']='bcc';self.assertIsNone(build_hcp_domain_graph(c))

    def test_patch_boundary_uses_only_measured_edges(self):
        # One square with diagonal contacts excluded at 1.01a has no triangles.
        c=fixture([(10,10,10),(11,10,10),(10,11,10),(11,11,10)],[(0,0,1)]*4)
        self.assertEqual(build_hcp_domain_graph(c,contact_in_a=1.01)['patches'],[])

    def test_planar_contact_triangles_have_closed_boundary(self):
        h=3**.5/2
        c=fixture([(10,10,10),(11,10,10),(10.5,10+h,10),(11.5,10+h,10)],[(0,0,1)]*4)
        g=build_hcp_domain_graph(c,contact_in_a=1.01)
        self.assertEqual(len(g['patches']),1)
        p=g['patches'][0];self.assertEqual(len(p['triangles']),2)
        self.assertEqual(p['boundary_status'],'closed_graph_boundary')
        edges={tuple(sorted(x['coord_indices'])) for x in g['edges']}
        self.assertTrue(all(tuple(sorted(e)) in edges for e in p['boundary_edges']))
        self.assertEqual(len(p['boundary_edges']),4)

class PairIngestionTests(unittest.TestCase):
    def test_multi_occupants_and_neutral_thresholds(self):
        from savi.hcp_domain_graph import extract_hcp_displacement_pairs
        c=dict(structure='hcp',lat_param=1.,box=[10,0,0],coords=[
            [9.9,2,2,0,0,0], [9.8,2,2,1,0,0], [0.1,2,2,1,0,1],
            [9.7,2,2,1,0,0], [0.2,2,2,1,0,1],
            [5,5,5,0,-1,0], [5.01,5,5,1,-1,0],
            [1,1,1,0,2,1]],co_defects=[5,7,8])
        d=extract_hcp_displacement_pairs(c);p=d['pairs']
        self.assertEqual([x['role'] for x in p], ['surviving_dumbbell']*2+['neutral_threshold'])
        self.assertEqual([x['coord_index'] for x in p],[2,4,6]);self.assertEqual(p[0]['cluster'],'0')
        self.assertEqual(d['vacancy_indices'],[7]);self.assertEqual(d['periodic_axes'],[True,False,False])
        self.assertAlmostEqual(p[0]['displacement'][0],.3)
        self.assertAlmostEqual(p[2]['displacement_length'],.01)
        self.assertEqual(p[0]['group_span'],[0,5]);self.assertEqual(d['uncovered_sia_indices'],[])

    def test_malformed_groups_do_not_become_pairs(self):
        from savi.hcp_domain_graph import extract_hcp_displacement_pairs
        c=dict(structure='hcp',lat_param=1.,box=[10,0,0],coords=[
            [1,1,1,0,1,1],[1.1,1,1,1,1,0],
            [2,2,2,0,1,0],[2.1,2,2,1,1,1],
            [3,3,3,0,1,0],[3.1,3,3,1,1,0],[3.2,3,3,0,1,1],
            [4,4,4,0,1,0],[4.1,4,4,1,1,0],[float('nan'),4,4,1,1,1]],co_defects=[2,4,7,10])
        d=extract_hcp_displacement_pairs(c)
        self.assertEqual(d['pairs'],[]);self.assertEqual(len(d['rejected_groups']),4)
        self.assertEqual(d['uncovered_sia_indices'],[3,9]);self.assertEqual(d['vacancy_indices'],[0,6])
        for ends in ([0],[11],[2,2],[2.5]):
            c['co_defects']=ends
            with self.assertRaises(ValueError):extract_hcp_displacement_pairs(c)
        c['structure']='fcc';self.assertIsNone(extract_hcp_displacement_pairs(c))

    def test_partial_periodic_axes_in_graph(self):
        c=fixture([(9.8,2,2),(.2,2,2)],[(0,0,1)]*2,box=10)
        c['box']=[10,0,0]
        self.assertEqual(len(build_hcp_domain_graph(c)['edges']),1)
        c['coords'][5][1]=12
        self.assertEqual(len(build_hcp_domain_graph(c)['edges']),0)
