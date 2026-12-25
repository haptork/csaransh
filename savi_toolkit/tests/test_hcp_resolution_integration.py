import copy
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np
sys.path.append(str(Path(__file__).resolve().parents[1]/'anuvikar'))
from savi.interface import bhransha_vivechan
from savi.easy import process_xyz
from savi.cascade_to_json import export_cascade_for_threejs


class ResolutionIntegrationTests(unittest.TestCase):
    def test_interface_default_opt_out_and_cubic(self):
        def case(structure):
            return dict(structure=structure,lat_param=1.,lat_c=1.6,box=[10]*3,coords=[],co_defects=[],clusters={},cluster_sizes={},n_defects=0,input_source='test')
        resolver=Mock(return_value=None);module=ModuleType('savi.hcp_signed_support');module.resolve_hcp_displacement=resolver
        with patch.dict('sys.modules',{'savi.hcp_signed_support':module}), patch('savi.interface.set_crystal_physics'), patch('savi.interface.get_structure',side_effect=lambda c:c['structure']),patch('savi.interface.get_nn_distances',return_value=(1,2,3)),patch('savi.interface.get_or_build_lattice_groups',return_value=({},{})),patch('savi.interface.getPointDefectLines',return_value=[]),patch('savi.interface.analyze_loop_lengths',return_value={}):
            c=case('hcp');bhransha_vivechan(c)
            resolver.assert_called_once_with(c);self.assertEqual(c['loops'],{})
            with self.assertRaises(TypeError):  # prior-frame axis hint removed (WP 8)
                bhransha_vivechan(case('hcp'),hcp_displacement_axis=[0,0,1])
            resolver.reset_mock();c['hcp_displacement_resolution']={'stale':True}
            bhransha_vivechan(c,resolve_hcp_displacement=False);resolver.assert_not_called();self.assertNotIn('hcp_displacement_resolution',c)
            bhransha_vivechan(case('bcc'));resolver.assert_not_called()

    def test_composite_plane_public_entry_points(self):
        from savi.analysis import vivechana_pravaha
        with self.assertRaisesRegex(ValueError, 'composite_plane'):
            bhransha_vivechan({}, composite_plane='unknown')
        cascade = {'version': '1.0'}
        with patch('savi.analysis.bhransha_vivechan', return_value=cascade) as run:
            vivechana_pravaha(cascade, dislocations_only=True,
                              dislocation_kwargs={'composite_plane': 'basal'})
        self.assertEqual(run.call_args.kwargs['composite_plane'], 'basal')

    def test_export_is_additive_hcp_only(self):
        c=dict(structure='hcp',lat_param=1.,lat_c=1.6,box=[10]*3,coords=[],loops={},clusters={},cluster_sizes={},n_sia=0,n_vac=0,
               hcp_displacement_resolution={'sample':np.array([1.,2.,3.])})
        raw=copy.deepcopy(c);native=export_cascade_for_threejs(c)
        self.assertEqual(native['hcpDisplacementResolution'],{'sample':[1.,2.,3.]})
        np.testing.assert_equal(c['hcp_displacement_resolution']['sample'],raw['hcp_displacement_resolution']['sample'])
        c['structure']='bcc';self.assertNotIn('hcpDisplacementResolution',export_cascade_for_threejs(c))

    def test_process_resolves_once_respects_opt_out_and_rejects_removed_options(self):
        from contextlib import ExitStack
        calls=[];base=dict(version='1.0',structure='hcp',lat_param=1.,lat_c=1.6,box=[10]*3,coords=[],co_defects=[],loops={'1':[]},clusters={},cluster_sizes={},n_sia=0,n_vac=0)
        def dislocation(c,**kw):
            self.assertNotIn('hcp_displacement_axis',kw)
            calls.append(('core',kw['resolve_hcp_displacement']))
            return c
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            path=Path(tmp)/'x.dump';path.touch()
            stack.enter_context(patch('pysrc.cascade_processor.get_default_config',return_value={}))
            stack.enter_context(patch('pysrc.cascade_processor.get_info_templates',return_value=({},{})))
            run=stack.enter_context(patch('pysrc.cascade_processor.process_xyz_file',side_effect=lambda *a:(True,copy.deepcopy(base))))
            stack.enter_context(patch('savi.migrate.migrate_one',side_effect=lambda c:c))
            stack.enter_context(patch('savi.analysis.bhransha_vivechan',side_effect=dislocation))
            stack.enter_context(patch('savi.coord_labels.label_cascade_coordinates',side_effect=lambda c:c))
            stack.enter_context(patch('savi.easy._audit_hcp_population'))
            stack.enter_context(patch('savi.hcp_complexes.annotate_hcp_components'))
            common=dict(material=dict(structure='hcp',lat_param=1.,lat_c=1.6),output_dir=tmp,visualize=False,dislocations_only=True)
            process_xyz(path,**common)
            self.assertEqual(calls,[('core',True)]);self.assertEqual(run.call_count,1)
            calls.clear();process_xyz(path,resolve_hcp_displacement=False,**common)
            self.assertEqual(calls,[('core',False)])
            # the legacy HCP re-read options are rejected, never silently ignored
            calls.clear();run.reset_mock()
            for removed in (dict(reconstruct_hcp_c=True),dict(reassign_hcp_rows=False),dict(collective_hcp_c=True),
                            dict(hcp_column_assignment=True),dict(hcp_row_direction=[0,0,1]),
                            dict(hcp_component_columns=[[0,0]]),dict(hcp_displacement_axis=[1,0,0])):
                with self.assertRaises(TypeError):
                    process_xyz(path,**common,**removed)
            with self.assertRaises(ValueError):
                process_xyz(path,row_assignment='legacy',**common)
            self.assertEqual(calls,[]);run.assert_not_called()
