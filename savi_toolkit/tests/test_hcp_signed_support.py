"""Column conservation, missing direction, and signed primitive safeguards."""
import copy
import unittest
import numpy as np
from savi.hcp_signed_support import resolve_hcp_displacement

def vacancy_plate(isotropic=False):
    a,c=1.,1.6
    b=np.array([a,0.,c]); axis=b/np.linalg.norm(b)
    y=np.array([0.,1.,0.]); t=np.cross(axis,y)
    # Two occupied sides of vacancies, together removing one translation's
    # worth per transverse area. Neutral dipoles parallel to b vanish under
    # projection but supply a signed displacement axis independently.
    step=np.sqrt(2/(4*np.linalg.norm(b)/(np.sqrt(3)*a*a*c)))
    coords=[]; ends=[];directions=np.eye(3)
    for i in range(-5,6):
        for j in range(-5,6):
            if i*i+j*j>25:continue
            for side in (-1,1):
                p=20+step*(i*y+j*t)+side*2*axis
                coords.append([*p,0,1,1]);ends.append(len(coords))
                for k in range(3):
                    unit=directions[k] if isotropic else axis
                    q=p+.9*axis
                    coords.extend([[*q,0,1,0],[*(q+side*.3*unit),1,1,0]]);ends.append(len(coords))
    return dict(structure='hcp',lat_param=a,lat_c=c,box=[40.]*3,coords=coords,
                co_defects=ends,loops={},loop_stats={})

class SignedSupport(unittest.TestCase):
    def test_conserved_plate_with_no_raw_loop(self):
        frame=vacancy_plate();old=copy.deepcopy(frame)
        r=resolve_hcp_displacement(frame)
        self.assertEqual(r['status'],'resolved_projected_support')
        self.assertEqual(r['frame_net_excess'],-162)
        self.assertEqual(r['local_net_excess'],r['frame_net_excess'])
        self.assertEqual(r['footprint']['points'][0],r['footprint']['points'][-1])
        self.assertLess(abs(r['footprint']['area_A2']/r['one_translation_area_A2']-1),.1)
        self.assertEqual(frame['coords'],old['coords']);self.assertEqual(frame['loops'],{})
        self.assertFalse(r['footprint']['physical_perimeter_resolved'])

    def test_unresolved_axis_stays_unresolved(self):
        frame=vacancy_plate(isotropic=True)
        self.assertEqual(resolve_hcp_displacement(frame)['status'],'direction_unresolved')
        self.assertEqual(frame['loop_stats']['n_resolved_projected_complexes'],0)
        with self.assertRaises(TypeError):   # prior-frame axis hint removed (WP 8)
            resolve_hcp_displacement(frame,axis_hint=[1,0,1.6])

    def test_two_separate_clusters(self):
        c=vacancy_plate()
        for r in c['coords'][len(c['coords'])//2:]:r[4]=2
        self.assertIsNone(resolve_hcp_displacement(c));self.assertNotIn('hcp_displacement_resolution',c)
