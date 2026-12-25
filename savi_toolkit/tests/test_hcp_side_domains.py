import copy,unittest
import numpy as np
from savi.hcp_side_domains import fit_hcp_side_domains


def sample(mixed=False,tear=False):
 c=dict(structure='hcp',lat_param=1.,box=[40.,40.,40.],coords=[],co_defects=[])
 for side,z in enumerate([15.,23.]):
  for x in range(-4,5):
   for y in range(-4,5):
    if x*x+y*y>16 or (tear and x==0):continue
    p=np.array([20.+x,20.+y,z]);v=np.array([1.,0.,0.]) if mixed and side else np.array([0.,0.,1.]);n=len(c['coords'])
    c['coords'] += [[*(p-.25*v),0,1,0],[*(p-.5*v),1,1,0],[*p,1,1,1]];c['co_defects'].append(n+3)
 return c

class SideDomains(unittest.TestCase):
 def test_two_measured_planes_lift_closed_actual_source_rims_without_mutating(self):
  c=sample();before=copy.deepcopy(c);r=fit_hcp_side_domains(c)['clusters'][0]
  self.assertTrue(r['accepted']);self.assertTrue(r['two_supported_closed_boundaries']);self.assertFalse(r['physical_perimeter_resolved']);self.assertEqual(c,before)
  for side in r['sides']:
   self.assertEqual(side['rim_points'][0],side['rim_points'][-1]);self.assertTrue(all(c['coords'][i][:3]==p for i,p in zip(side['rim_coord_indices'],side['rim_points'])))
 def test_independently_coherent_perpendicular_constituents_do_not_pass_two_side_admission(self):
  r=fit_hcp_side_domains(sample(mixed=True))['clusters'][0];self.assertFalse(r['accepted'])
 def test_torn_sides_do_not_get_bridged_into_closed_boundaries(self):
  r=fit_hcp_side_domains(sample(tear=True),edge_in_a=1.5)['clusters'][0];self.assertFalse(r['two_supported_closed_boundaries'])
 def test_periodic_equivalent_translation_retains_split_populations(self):
  c=sample();base=fit_hcp_side_domains(c)['clusters'][0]
  for row in c['coords']:row[:3]=((np.array(row[:3])+[19.,0.,19.])%40.).tolist()
  moved=fit_hcp_side_domains(c)['clusters'][0];self.assertEqual(moved['accepted'],base['accepted']);self.assertEqual([x['members'] for x in moved['sides']],[x['members'] for x in base['sides']])
 def test_multi_occupant_surviving_pairs_are_not_dropped(self):
  c=sample();rows=[];ends=[]
  for i in range(0,len(c['coords']),3):
   group=copy.deepcopy(c['coords'][i:i+3]);group.append(copy.deepcopy(group[-1]));group[-1][0]+=.05;rows.extend(group);ends.append(len(rows))
  c['coords']=rows;c['co_defects']=ends;r=fit_hcp_side_domains(c)
  self.assertEqual(r['clusters'][0]['members'],len(rows)//2);self.assertEqual(r['uncovered_sia_indices'],[])
 def test_invalid_thresholds_fail_explicitly(self):
  with self.assertRaises(ValueError):fit_hcp_side_domains(sample(),edge_in_a=-1)
if __name__=='__main__':unittest.main()
