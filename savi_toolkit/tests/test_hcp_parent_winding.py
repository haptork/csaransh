from copy import deepcopy
import unittest

from savi.hcp_native_partials import _parent_winding


def observe(vector, vacancies=12, interstitials=0):
    sector = [[0, 0, 0], None, None, vector, vector]
    return dict(basal_parent_winding=dict(status='evaluated', rims=[
        dict(vacancies=vacancies, interstitials=interstitials,
             sector_vectors_sixths=[deepcopy(sector) for _ in range(8)])]))


class ParentWinding(unittest.TestCase):
    def test_enclosed_vector_requires_full_coverage_and_consistency(self):
        data = observe([0, 0, -6])
        original = deepcopy(data)
        assert _parent_winding(data)['rims'][0]['family'] == 'c'
        assert data == original
        evaluated = _parent_winding(data)
        assert _parent_winding({'basal_parent_winding': evaluated}) == evaluated
        sectors = data['basal_parent_winding']['rims'][0]['sector_vectors_sixths']
        sectors[-1][3] = None
        assert _parent_winding(data)['rims'][0]['reason'] == 'incomplete_outer_coverage'
        sectors[-1][3] = [0, 0, -3]
        assert _parent_winding(data)['rims'][0]['reason'] == 'differing_outer_vectors'

        sectors[-1][3] = [0, 0, -6]
        sectors[-1][1] = [0, 0, -3]
        assert _parent_winding(data)['rims'][0]['reason'] == 'distinct_inner_translation'
        sectors[-1] = []
        assert _parent_winding(data)['rims'][0]['reason'] == 'incomplete_outer_coverage'

    def test_fractional_opposite_and_unmeasured_rims_abstain(self):
        for v in ([0, 0, 0], [0, 0, -3], [0, 0, 6], [3, 1, -6]):
            assert _parent_winding(observe(v))['rims'][0]['status'] == 'unresolved'
        assert _parent_winding({})['status'] == 'not_measured'
        for v in ([6, 0, 6], [-3, 3, 6]):
            assert _parent_winding(observe(v, 0, 12))['rims'][0]['vector_sixths'] == v
