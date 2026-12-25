"""Build a synthetic HCP interstitial loop and export it for CSaransh2."""
from pathlib import Path
from tempfile import TemporaryDirectory

from savi import process_xyz
from savi.cascade_to_json import export_cascade_for_threejs
from tests.test_row_assignment import A, C, ROW_C, lattice, platelet, write_dump


def main():
    cells = (20, 12, 12)
    positions, box = lattice(cells)
    positions, extra = platelet(positions, box, ROW_C, box / 2, (0, 0, 1), 12.0)
    material = dict(structure="hcp", lat_param=A, lat_c=C, xyz_file_type="LAMMPS-XYZ",
                    xyz_column_start=2, is_ref=False)
    output = Path("savi_output") / "loop.json"
    output.parent.mkdir(exist_ok=True)
    with TemporaryDirectory() as folder:
        snapshot = Path(folder) / "loop.dump"
        write_dump(snapshot, positions, box)
        record = process_xyz(
            snapshot, material=material, output_dir=folder,
            n_cells_x=cells[0], n_cells_y=cells[1], n_cells_z=cells[2],
            safe_run_checks=False, ignore_boundary_defects=False,
            dislocations_only=True, visualize=False,
        )
        export_cascade_for_threejs(record, str(output))
    print(f"Inserted {extra} atoms. Open {output} in CSaransh2.")


if __name__ == "__main__":
    main()
