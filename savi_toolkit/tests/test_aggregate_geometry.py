import copy
import unittest
from savi.aggregate_geometry import aggregate_envelopes

class AggregateGeometryTests(unittest.TestCase):
    def test_planar_envelope_carries_no_burgers_or_loop_claim_and_preserves_records(self):
        c={'coords':[[x,y,0,1,1,1,{'burgers_family':'<c+a>'},None,None,0,None,True,4,2] for x,y in [(0,0),(5,0),(5,5),(0,5)]],
           'loops':{'1':[{'burgers_type':'1/3<11-23>','length':20}]}}
        before=copy.deepcopy(c);r=aggregate_envelopes(c)
        self.assertEqual(c,before)
        self.assertEqual(len(r),1)
        self.assertFalse(r[0]['is_dislocation_loop'])
        self.assertIsNone(r[0]['burgers_vector'])
        self.assertEqual(r[0]['members'],4)
        self.assertAlmostEqual(r[0]['nonplanarity'],0)
        self.assertNotIn('hull_3d',r[0])

    def test_nonplanar_cluster_gets_a_polyhedron_and_explicit_projection(self):
        c={'coords':[[x,y,z,1,1,1] for x,y,z in [(0,0,0),(3,0,0),(0,3,0),(0,0,3)]]}
        r=aggregate_envelopes(c)
        self.assertGreater(r[0]['nonplanarity'],.1)
        self.assertGreater(r[0]['hull_3d']['volume'],0)
        self.assertFalse(r[0]['is_dislocation_loop'])

    def test_periodic_boundary_does_not_inflate_envelope(self):
        c={'box':[100,100,100],'coords':[[x,y,5,1,1,1] for x,y in [(99,4),(1,4),(1,6),(99,6)]]}
        r=aggregate_envelopes(c)[0]
        self.assertTrue(r['periodic_image_shifted'])
        self.assertAlmostEqual(r['projected_envelopes'][0]['area'],4)

    def test_free_interstitials_are_not_merged_into_an_aggregate(self):
        c={'coords':[[x,y,0,1,0,1] for x,y in [(0,0),(5,0),(0,5)]]}
        self.assertEqual(aggregate_envelopes(c),[])

    def test_review_trace_labels_cannot_masquerade_as_dislocation_loops(self):
        import plotly.graph_objects as go
        from savi.aggregate_geometry import add_aggregate_traces
        c={'coords':[[x,y,z,1,1,1] for x,y,z in [(0,0,0),(3,0,0),(0,3,0),(0,0,3)]]}
        fig=go.Figure()
        add_aggregate_traces(fig,aggregate_envelopes(c))
        self.assertEqual(len(fig.data),2)
        self.assertTrue(all('B unresolved; not a loop' in trace.name for trace in fig.data))
        before=len(fig.data)
        add_aggregate_traces(fig,[])
        self.assertEqual(len(fig.data),before)
