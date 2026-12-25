import copy
import unittest

import numpy as np

from savi.hcp_composite_field import _four_patches, _mixed_rim, parent_evidence, report_composites


def patch(x, y, z, sequence='HHHCCHH'):
    return dict(sites=12, center_A=[x,y,z], normal=[0,0,1],
                offset_bounds_A=[[-2,-2,-.3],[2,2,.3]], sequence=sequence)


class HcpCompositeField(unittest.TestCase):
    def setUp(self):
        self.patches=[patch(15,17,37),patch(22,17,39),patch(16,21,8),patch(22,21,10)]
        self.cascade=dict(box=[40,40,40],lat_param=2,lat_c=3,loops={'3':[
            dict(points=[[10,10,4],[26,10,4],[26,27,4],[10,27,4],[10,10,4]],burgers_type='label-free',
                 burgers_vector=[1,2,3],loop_type='interstitial'),
            dict(points=[[14,16,37],[18,16,37],[15,18,37],[14,16,37]],burgers_type='small'),
            dict(points=[[3,3,21],[3,7,21],[5,8,21],[3,3,21]],burgers_type='remote')]})
        self.field=dict(basal_parent_winding=dict(status='evaluated',rims=[]),
                        composite_patches=dict(status='evaluated',clusters=[dict(cluster_id=3,patches=self.patches)]))

    def test_four_patch_requires_stacking_and_two_levels_across_periodic_boundary(self):
        self.assertTrue(_four_patches({'patches':self.patches},[40,40,40],3))
        for z in (12,22):
            p=copy.deepcopy(self.patches)
            p[-1]['center_A'][-1]=z
            self.assertFalse(_four_patches({'patches':p},[40,40,40],3))
        self.assertFalse(_four_patches(dict(patches=self.patches, components=5),[40,40,40],3))
        self.patches[0]['sequence']='HH?CCHH'
        self.assertFalse(_four_patches({'patches':self.patches},[40,40,40],3))

    def test_perfect_and_partial_counts_and_replay(self):
        c=self.cascade
        c['hcp_parent_field']=parent_evidence(c,self.field)
        c['hcp_partial_analysis']=copy.deepcopy(self.field)
        report_composites(c,True)
        obj,=c['hcp_loop_analysis']['composites']
        self.assertEqual(obj['signature'],'two_level_basal_fault')
        self.assertEqual(obj['contour_indices'],[0,1])
        self.assertNotIn('burgers_vector',c['loops']['3'][0])
        self.assertNotIn('hcp_composite_role',c['loops']['3'][2])
        self.assertEqual(c['hcp_loop_analysis']['field_verified_partial_spans'],[])
        c.pop('hcp_partial_analysis')
        report_composites(c,False)
        view=copy.deepcopy(c['hcp_loop_analysis'])
        self.assertNotIn('signature',view['composites'][0])
        self.assertNotIn('field_verified_partial_spans',view)
        self.assertNotIn('objects',c['hcp_parent_field'])
        report_composites(c,False)
        self.assertEqual(c['hcp_loop_analysis'],view)
        c['loops']['3'][1]['points'][1][0]+=2
        report_composites(c,False)
        self.assertFalse(c['hcp_loop_analysis']['composites'])
        self.assertEqual(c['loops']['3'][0]['burgers_vector'],[1,2,3])

    def test_ambiguous_parent_remains_unassociated(self):
        c=self.cascade
        c['loops']['3'].append(copy.deepcopy(c['loops']['3'][0]))
        c['hcp_parent_field']=parent_evidence(c,self.field)
        report_composites(c,False)
        self.assertFalse(c['hcp_loop_analysis']['composites'])
        self.assertEqual(c['hcp_loop_analysis']['unassociated_clusters'],['3'])

    def test_mixed_rim_uses_signed_persistence_in_distinct_sectors(self):
        pure=[0,0,3];mixed=[-3,1,3]
        sectors=[[None]*5 for _ in range(8)]
        sectors[0]=[pure,pure,mixed,mixed,None]
        r=dict(sector_vectors_sixths=sectors,interstitials=5,vacancies=0,status='unresolved')
        self.assertFalse(_mixed_rim(r))
        sectors[3]=[None,mixed,mixed,None,None]
        self.assertTrue(_mixed_rim(r))
        self.assertFalse(_mixed_rim(dict(r,outer_vector_sixths=[0,0,6])))
        self.assertFalse(_mixed_rim(dict(r,vacancies=8)))

    def test_partial_archive_retains_measured_rim_without_new_patch_data(self):
        old = {'basal_parent_winding': {'status':'evaluated', 'rims':[]}}
        self.assertEqual(parent_evidence(self.cascade, old)['status'], 'partially_measured')

    def test_full_family_candidate_and_fractional_geometry_in_perfect_mode(self):
        loops = [dict(points=[[0,0,0],[2,0,0]], burgers_type=family, burgers_magnitude=3)
                 for family in ('<0001>', '1/6<20-23>')]
        c = dict(box=[30]*3, lat_param=3, loops={1:loops})
        report_composites(c, False)
        self.assertEqual([l['burgers_type'] for l in loops], ['<0001>', 'undetermined'])
        self.assertNotIn('burgers_magnitude', loops[1])
        report = c['hcp_loop_analysis']
        self.assertEqual(report['perfect_family_contours'][0]['evidence'], 'contour_assignment')
        self.assertEqual(report['full_enclosures'], [])
        self.assertNotIn('field_verified_partial_spans', report)

    def test_a_dissociated_parent_is_not_made_a_composite_envelope(self):
        from savi.hcp_composite_field import _locator
        parent = dict(points=[[10,10,4],[26,10,4],[26,27,4],[10,27,4],[10,10,4]], burgers_type='1/3<11-23>',
                      burgers_vector=[1,2,3], loop_type='interstitial', loop_index=0,
                      dissociated=dict(parent='<c+a>_0', pieces=[{}, {}]))
        beside = dict(points=[[3,3,21],[3,7,21],[5,8,21],[3,3,21]], burgers_type='1/3<11-20>', loop_index=1)
        c = dict(box=[40,40,40], lat_param=2, lat_c=3, loops={'3': [parent, beside]},
                 hcp_parent_field=dict(status='evaluated', objects=[dict(cluster_id='3', signature='two_level_basal_fault',
                                                                         contours=[_locator(parent), _locator(beside)])]))
        report_composites(c, False)
        self.assertEqual((parent['burgers_type'], parent['burgers_vector']), ('1/3<11-23>', [1,2,3]))
        self.assertEqual(parent['field_object'], dict(signature='two_level_basal_fault', contours=2))
        self.assertNotIn('hcp_composite_role', parent)
        self.assertNotIn('hcp_composite_role', beside)
        self.assertEqual(c['hcp_loop_analysis']['composites'], [])
        # one contour read as c+a by the loop stage keeps its vector too (the stepped loop at the minimum, atom file)
        del parent['dissociated'], parent['field_object']
        beside = dict(points=[[3,3,21],[3,7,21],[5,8,21],[3,3,21]], burgers_type='1/3<11-20>', loop_index=1)
        c['loops'] = {'3': [parent, beside]}
        c['structure'] = 'hcp'
        c['hcp_parent_field'] = dict(status='evaluated', objects=[dict(cluster_id='3', signature='two_level_basal_fault',
                                                                         contours=[_locator(parent), _locator(beside)])])
        report_composites(c, False)
        self.assertEqual((parent['burgers_type'], parent['field_object']['contours']), ('1/3<11-23>', 2))
        self.assertNotIn('hcp_composite_role', beside)
        self.assertEqual(beside['burgers_type'], '1/3<10-10>')       # the basal outline beside it is its p partial
        # the same field object on a loop with no full vector read still makes the envelope
        del parent['field_object']
        parent['burgers_type'] = '1/3<11-20>'
        c['hcp_parent_field'] = dict(status='evaluated', objects=[dict(cluster_id='3', signature='two_level_basal_fault',
                                                                         contours=[_locator(parent)])])
        report_composites(c, False)
        self.assertEqual((parent['burgers_type'], parent['hcp_composite_role']), ('||#', 'envelope'))
