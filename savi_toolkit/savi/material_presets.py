"""
Material presets for common crystal structures.

Each preset contains the parameters needed for AnuVikar/SAVI processing.
Values sourced from literature and existing config files.
"""

PRESETS = {
    "Zr": {
        "structure": "hcp",
        "lat_param": 3.232,
        "lat_c": 5.147,
        "ca_ratio": 1.633,
        "xyz_column_start": 2,
        "xyz_file_type": "LAMMPS-XYZ",
        "is_ref": True,
        "substrate": "Zr",
    },
    "W": {
        "structure": "bcc",
        "lat_param": 3.17,
        "xyz_column_start": 3,
        "xyz_file_type": "LAMMPS-XYZ",
        "is_ref": False,
        "substrate": "W",
    },
    "Fe": {
        "structure": "bcc",
        "lat_param": 2.87,
        "xyz_column_start": 3,
        "xyz_file_type": "LAMMPS-XYZ",
        "is_ref": False,
        "substrate": "Fe",
    },
    "Cu": {
        "structure": "fcc",
        "lat_param": 3.615,
        "xyz_column_start": 3,
        "xyz_file_type": "LAMMPS-XYZ",
        "is_ref": False,
        "substrate": "Cu",
    },
}


def get_preset(material):
    """Get material preset by name (case-insensitive)."""
    key = material.strip().capitalize()
    if key not in PRESETS:
        available = ", ".join(PRESETS.keys())
        raise ValueError(f"Unknown material '{material}'. Available: {available}")
    return dict(PRESETS[key])  # return a copy
