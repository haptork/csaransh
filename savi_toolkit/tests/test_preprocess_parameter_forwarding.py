import sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.append(str(Path(__file__).resolve().parents[1]/'anuvikar'))
from savi.easy import process_xyz
class PreprocessInputs(unittest.TestCase):
    def test_explicit_c_and_rectangular_cells_reach_preprocessing(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'frame.dump';path.touch()
            with patch('pysrc.cascade_processor.process_xyz_file',side_effect=RuntimeError('captured')) as call:
                with self.assertRaisesRegex(RuntimeError,'captured'):
                    process_xyz(path,material=dict(structure='hcp',lat_param=3.,lat_c=4.),output_dir=directory,visualize=False,lat_c=5.,n_cells_x=30,n_cells_y=18,n_cells_z=20)
                info=call.call_args.args[0]
                self.assertEqual(info['lat_c'],5.)
                self.assertEqual([info['n_cells_'+x] for x in 'xyz'],[30,18,20])

    def test_mac_library_discovery_does_not_choose_linux_build(self):
        from savi.easy import _try_set_lib_path
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for folder,ext in [('_build','.so'),('_build_mac','.dylib')]:
                (root/folder).mkdir()
                (root/folder/('libanuvikar_shared'+ext)).touch()
            cfg={}
            with patch('sys.path',[directory]),patch('sys.platform','darwin'):
                _try_set_lib_path(cfg)
            self.assertEqual(Path(cfg['anuvikar_lib']).parent.name,'_build_mac')

    def test_population_audit_uses_anuvikar_count_and_its_contract(self):
        # WP 8: the audit no longer opens the frame; it uses AnuVikar's n_atoms_read.
        from savi.easy import _audit_hcp_population
        info=dict(structure='hcp',xyz_file_type='LAMMPS-XYZ',xyz_column_start=2,
                  n_cells_x=4,n_cells_y=4,n_cells_z=4,is_ref=False)
        cfg=dict(ignore_boundary_defects=False)
        cascade=lambda **k:dict(dict(n_atoms_read=257,box=[10,4*17.3205/4*1.0,16],n_sia=1,n_vac=0),**k)
        c=cascade();a=_audit_hcp_population(info,c,cfg)
        self.assertEqual((a['status'],a['atom_count'],a['site_count']),('passed',257,256))
        self.assertEqual(c['hcp_population_audit'],a)
        for change in [dict(structure='bcc'),dict(is_ref=True),dict(n_cells_z=-1),dict(xyz_column_start=3)]:
            self.assertIsNone(_audit_hcp_population(dict(info,**change),cascade(),cfg))
        self.assertIsNone(_audit_hcp_population(info,cascade(),{}))
        self.assertIsNone(_audit_hcp_population(info,cascade(),dict(cfg,all_frames=1)))
        self.assertIsNone(_audit_hcp_population(info,cascade(box=[10,10,16]),cfg))
        self.assertIsNone(_audit_hcp_population(info,cascade(n_atoms_read=-1),cfg))
        with self.assertRaisesRegex(RuntimeError,'conservation failed'):
            _audit_hcp_population(info,cascade(n_sia=3),cfg)
