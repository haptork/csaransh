import unittest
from savi.easy import _audit_hcp_population

class HcpPopulationConservation(unittest.TestCase):
    def test_atom_site_difference_allows_frenkel_pairs_but_rejects_lost_sites(self):
        # The atom count comes from AnuVikar's record (n_atoms_read); the frame is not reopened (WP 8).
        info=dict(structure='hcp',is_ref=False,xyz_file_type='LAMMPS-XYZ',xyz_column_start=2,
                  n_cells_x=2,n_cells_y=2,n_cells_z=2)
        box=[6.4,11.0851251684,10.2]
        cfg=dict(ignore_boundary_defects=False)
        cascade=dict(n_atoms_read=31,box=box,n_sia=2,n_vac=3)
        audit=_audit_hcp_population(info,cascade,cfg)
        self.assertEqual(audit['expected_net_excess'],-1)
        self.assertEqual(audit['status'],'passed')
        with self.assertRaisesRegex(RuntimeError,'population conservation failed'):
            _audit_hcp_population(info,dict(n_atoms_read=31,box=box,n_sia=2,n_vac=4),cfg)
        self.assertIsNone(_audit_hcp_population(info,dict(n_atoms_read=31,box=box,n_sia=2,n_vac=4),dict(ignore_boundary_defects=True)))
        self.assertIsNone(_audit_hcp_population(dict(info,structure='bcc'),{},cfg))
