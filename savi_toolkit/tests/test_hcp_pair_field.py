import unittest
import numpy as np
from savi.hcp_partial_runtime import analyze_hcp_partials


class BasalPairField(unittest.TestCase):
    def test_jump_uses_upper_minus_lower_across_periodic_boundary(self):
        a,c=3.,4.8
        box=np.array([30.,30*np.sqrt(3),48.])
        lower=np.array([2.,3.,47.]); upper=(lower+[a/2,a/(2*np.sqrt(3)),c/2])%box
        rows=[upper,upper+[.5,.25,0],lower,lower+[-.5,0,0]]
        data=dict(box=box,lat_param=a,lat_c=c,coords=rows,co_defects=[2,4],
                  hcp_partial_analysis={'status':'ok','branches':[{'line_id':99}]})
        result=analyze_hcp_partials(data)
        self.assertEqual(result['interlayer_bonds'],1)
        np.testing.assert_allclose(result['bonds'][0]['jump'],[1.,.25,0])
        self.assertEqual(result['branches'],[])
