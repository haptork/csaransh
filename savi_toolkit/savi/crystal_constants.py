"""
Crystal structure constants and utilities for BCC, FCC, and HCP lattices.

This module provides structure-aware constants for dislocation analysis.
All calculations use cascade['lat_param'] and cascade['structure'].

NN Distance Formulas:
- BCC: NN1 = a*sqrt(3)/2 ~ 0.866a, NN2 = a, NN3 = a*sqrt(2) ~ 1.414a
- FCC: NN1 = a/sqrt(2) ~ 0.707a, NN2 = a, NN3 = a*sqrt(3/2) ~ 1.225a
- HCP: NN1 = a (basal), NN2 depends on c/a ratio, NN3 = sqrt(a^2/3 + c^2/4)
"""
import logging
import math

logger = logging.getLogger(__name__)

# =============================================================================
# NEAREST NEIGHBOR MULTIPLIERS (structure-dependent)
# =============================================================================

# BCC multipliers
BCC_NN1_MULT = math.sqrt(3) / 2      # 0.8660254037844386
BCC_NN2_MULT = 1.0
BCC_NN3_MULT = math.sqrt(2)          # 1.4142135623730951

# FCC multipliers
FCC_NN1_MULT = 1 / math.sqrt(2)      # 0.7071067811865476
FCC_NN2_MULT = 1.0
FCC_NN3_MULT = math.sqrt(3/2)        # 1.224744871391589

# HCP multipliers (for ideal c/a = sqrt(8/3) ~ 1.633)
HCP_IDEAL_C_OVER_A = math.sqrt(8/3)  # 1.6329931618...
HCP_NN1_MULT = 1.0                   # In-plane neighbor
HCP_NN2_MULT = 1.0                   # Second neighbor
HCP_NN3_MULT = math.sqrt(1/3 + HCP_IDEAL_C_OVER_A**2/4)

# Structure multiplier mapping
NN_MULTIPLIERS = {
    'bcc': (BCC_NN1_MULT, BCC_NN2_MULT, BCC_NN3_MULT),
    'fcc': (FCC_NN1_MULT, FCC_NN2_MULT, FCC_NN3_MULT),
    'hcp': (HCP_NN1_MULT, HCP_NN2_MULT, HCP_NN3_MULT),
}

# =============================================================================
# DISTANCE TOLERANCE MULTIPLIERS (structure-dependent)
# =============================================================================

BCC_DISTTOL_MULT = math.sqrt(3)
FCC_DISTTOL_MULT = math.sqrt(2)
HCP_DISTTOL_MULT = math.sqrt(3)

DISTTOL_MULTIPLIERS = {
    'bcc': BCC_DISTTOL_MULT,
    'fcc': FCC_DISTTOL_MULT,
    'hcp': HCP_DISTTOL_MULT,
}

TOLPAR_MULT = 0.5

# =============================================================================
# MILLER INDEX TOLERANCE FACTORS (for forceAlign)
# =============================================================================
# These control lattice-parameter-scaled tolerances for Miller index matching
# Tuned for W (BCC, a=3.165Å) and scale proportionally with lattice parameter

# Base factor for per-direction tolerance: milErrTol = MILLER_BASE_FACTOR * a0_in_that_direction
MILLER_BASE_FACTOR = 0.065

# Safety factor for total tolerance: milErrTotTol = sum(per_direction_tol) * MILLER_TOTAL_FACTOR
MILLER_TOTAL_FACTOR = 0.6

# =============================================================================
# ANGULAR TOLERANCES
# =============================================================================

DEFAULT_ANGULAR_TOLERANCES = {
    'angleTol_parallel': 26,
    'angleTol_ring': 60,
    'angleBlocking': 45,
    'forceAlign_tol': 18,
    'neighbor_angleTol': 25,
    'ang1': 60,
    'ang2': 90,
    'tol2': 12,
    'millerAngleTol': [15, 27],
}

HCP_ANGULAR_TOLERANCES = {
    'angleTol_parallel': 28,
    'angleTol_ring': 60,
    'angleBlocking': 45,
    'forceAlign_tol': 20,
    'neighbor_angleTol': 27,
    'ang1': 60,
    'ang2': 90,
    'tol2': 14,
    'millerAngleTol': [17, 30],
}

ANGULAR_TOLERANCES = {
    'bcc': DEFAULT_ANGULAR_TOLERANCES.copy(),
    'fcc': DEFAULT_ANGULAR_TOLERANCES.copy(),
    'hcp': HCP_ANGULAR_TOLERANCES.copy(),
}

# =============================================================================
# THRESHOLD FACTORS
# =============================================================================

DEFAULT_THRESHOLD_FACTOR = 0.345

THRESHOLD_FACTORS = {
    'bcc': DEFAULT_THRESHOLD_FACTOR,
    'fcc': DEFAULT_THRESHOLD_FACTOR,
    'hcp': DEFAULT_THRESHOLD_FACTOR,
}

# =============================================================================
# SURFACE NEIGHBOR LIMITS (for border/bulk segregation)
# =============================================================================
# Lines with fewer neighbors than surfaceNeighLimit are classified as border lines
# Lines with surfaceNeighLimit or more neighbors are classified as bulk lines

# BCC neighbor limits by orientation family (verdict)
# verdict 3 (111) typically has more neighbors than verdict 1 (100) or 2 (110)
BCC_SURFACE_NEIGH_LIMITS = {
    1: 4,  # 100 family
    2: 4,  # 110 family
    3: 5,  # 111 family
    'default': 4,
}

# FCC neighbor limits by orientation family (verdict)
# Similar structure to BCC, but may need tuning
FCC_SURFACE_NEIGH_LIMITS = {
    1: 4,  # 100 family
    2: 5,  # 110 family
    3: 5,  # 111 family
    'default': 4,
}

# HCP neighbor limits by Burgers vector family (verdict)
# verdict is a string: '<a>', '<c>', or '<c+a>'
HCP_SURFACE_NEIGH_LIMITS = {
    '<a>': 4,      # Basal slip (fewer neighbors in basal plane)
    '<c>': 5,      # c-direction
    '<c+a>': 5,    # Mixed c+a type (pyramidal)
    'default': 5,  # Default for HCP is 5 except basal
}

SURFACE_NEIGH_LIMITS = {
    'bcc': BCC_SURFACE_NEIGH_LIMITS,
    'fcc': FCC_SURFACE_NEIGH_LIMITS,
    'hcp': HCP_SURFACE_NEIGH_LIMITS,
}

# =============================================================================
# HABIT PLANES
# =============================================================================

HABIT_PLANES = {
    'fcc': {
        'primary': [(1, 1, 1)],
        'secondary': [(1, 0, 0)],
        'tertiary': [(1, 1, 0), (1, 1, 2), (2, 2, 1), (1, 1, 3)]
    },
    'bcc': {
        'primary': [(1, 1, 0)],
        'secondary': [(1, 0, 0)],
        'tertiary': [(1, 1, 2), (1, 1, 1)]
    },
    'hcp': {
        'primary': [(0, 0, 0, 1)],         # Basal
        'secondary': [(1, 0, -1, 0)],      # Prismatic
        'tertiary': [(1, 0, -1, 1), (1, 1, -2, 2)]  # Pyramidal
    },
}

# HCP slip systems
HCP_SLIP_SYSTEMS = {
    'basal_a': {'plane': (0, 0, 0, 1), 'burgers': (1, 1, -2, 0), 'type': '<a>'},
    'prismatic_a': {'plane': (1, 0, -1, 0), 'burgers': (1, 1, -2, 0), 'type': '<a>'},
    'pyramidal_I_a': {'plane': (1, 0, -1, 1), 'burgers': (1, 1, -2, 0), 'type': '<a>'},
    'pyramidal_I_c+a': {'plane': (1, 0, -1, 1), 'burgers': (1, 1, -2, 3), 'type': '<c+a>'},
    'pyramidal_II_c+a': {'plane': (1, 1, -2, 2), 'burgers': (1, 1, -2, 3), 'type': '<c+a>'},
}

# =============================================================================
# BURGERS TYPE TABLES (hybrid inference)
# =============================================================================

FCC_BURGERS_TYPES = [
    {
        'type': '1/2<110>',
        'coeff': 0.5,
        'template': (1, 1, 0),
        'direction_family': '110',
        'habit_weights': {'{111}': 0.85, '{110}': 0.70, '{112}': 0.70, '{100}': 0.45},
    },
    {
        'type': '1/6<110>',
        'coeff': 1.0 / 6.0,
        'template': (1, 1, 0),
        'direction_family': '110',
        'habit_weights': {'{100}': 0.85, '{111}': 0.55, '{112}': 0.50, '{110}': 0.45},
    },
    {
        'type': '1/6<112>',
        'coeff': 1.0 / 6.0,
        'template': (1, 1, 2),
        'direction_family': '112',
        'habit_weights': {'{111}': 0.90, '{112}': 0.65, '{110}': 0.45, '{100}': 0.35},
    },
    {
        'type': '1/3<100>',
        'coeff': 1.0 / 3.0,
        'template': (1, 0, 0),
        'direction_family': '100',
        'habit_weights': {'{111}': 0.75, '{100}': 0.55, '{110}': 0.45, '{112}': 0.40},
    },
    {
        'type': '1/3<111>',
        'coeff': 1.0 / 3.0,
        'template': (1, 1, 1),
        'direction_family': '111',
        'habit_weights': {'{111}': 0.95, '{110}': 0.50, '{112}': 0.45, '{100}': 0.35},
    },
    {
        'type': '1/6<221>',
        'coeff': 1.0 / 6.0,
        'template': (2, 2, 1),
        'direction_family': '221',
        'habit_weights': {'{112}': 0.85, '{111}': 0.65, '{110}': 0.50, '{100}': 0.35},
    },
]

BCC_BURGERS_TYPES = [
    {'type': '1/2<111>', 'coeff': 0.5, 'template': (1, 1, 1), 'direction_family': '111',
     'habit_weights': {'{110}': 0.90, '{112}': 0.75, '{111}': 0.55, '{100}': 0.40}},
    {'type': '<100>', 'coeff': 1.0, 'template': (1, 0, 0), 'direction_family': '100',
     'habit_weights': {'{100}': 0.90, '{110}': 0.55, '{112}': 0.45, '{111}': 0.35}},
    {'type': '<110>', 'coeff': 1.0, 'template': (1, 1, 0), 'direction_family': '110',
     'habit_weights': {'{110}': 0.80, '{112}': 0.70, '{111}': 0.55, '{100}': 0.45}},
]

HCP_BURGERS_TYPES = [
    {'type': '1/3<11-20>', 'coeff': 1.0 / 3.0, 'template': (1, 1, -2, 0), 'direction_family': '<a>',
     'habit_weights': {'{0001}': 0.85, '{10-10}': 0.85, '{10-11}': 0.70, '{11-20}': 0.55}},
    {'type': '<0001>', 'coeff': 1.0, 'template': (0, 0, 0, 1), 'direction_family': '<c>',
     'habit_weights': {'{10-10}': 0.80, '{11-20}': 0.75, '{10-11}': 0.60, '{0001}': 0.40}},
    {'type': '1/3<11-23>', 'coeff': 1.0 / 3.0, 'template': (1, 1, -2, 3), 'direction_family': '<c+a>',
     'habit_weights': {'{10-11}': 0.90, '{11-22}': 0.85, '{10-10}': 0.55, '{0001}': 0.45}},
    # Frank partial c/2 + p (one pure bond half-step variant, see parent_directions.py)
    {'type': '1/6<20-23>', 'coeff': 1.0 / 6.0, 'template': (2, 0, -2, 3), 'direction_family': '<c/2+p>',
     'habit_weights': {'{0001}': 0.85, '{10-10}': 0.45, '{10-11}': 0.45, '{11-20}': 0.40}},
]

# =============================================================================
# SUPPORTED STRUCTURES
# =============================================================================

SUPPORTED_STRUCTURES = {'bcc', 'fcc', 'hcp'}

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_structure(cascade, default='bcc'):
    """Extract crystal structure from cascade data."""
    structure = cascade.get('structure', default)
    if isinstance(structure, str):
        structure = structure.lower()
    if structure not in SUPPORTED_STRUCTURES:
        logger.warning(f"Warning: Unknown structure '{structure}', defaulting to '{default}'")
        return default
    return structure


def get_nn_multipliers(structure):
    """Get NN distance multipliers for a given crystal structure."""
    structure = structure.lower() if isinstance(structure, str) else structure
    if structure not in NN_MULTIPLIERS:
        raise ValueError(f"Unsupported structure: {structure}")
    return NN_MULTIPLIERS[structure]


def get_nn_distances(cascade):
    """Calculate actual NN distances from cascade data."""
    lattice_const = cascade['lat_param']
    structure = get_structure(cascade)

    if structure == 'hcp':
        a = lattice_const
        lattice_params = cascade.get('lattice_params', None)
        if lattice_params and 'c' in lattice_params:
            c = lattice_params['c']
        else:
            c = a * HCP_IDEAL_C_OVER_A

        nn1 = a
        nn2_inplane = a * math.sqrt(3)
        nn2_interlayer = math.sqrt(a**2/3 + c**2/4)
        nn2 = min(nn2_inplane, nn2_interlayer)
        nn3 = math.sqrt(a**2/3 + c**2/4)
        return (nn1, nn2, nn3)

    nn1_mult, nn2_mult, nn3_mult = get_nn_multipliers(structure)
    return (
        lattice_const * nn1_mult,
        lattice_const * nn2_mult,
        lattice_const * nn3_mult
    )


def get_nn_distances_from_params(lattice_const, structure, c_over_a=None):
    """Calculate NN distances from explicit parameters.

    Args:
        lattice_const: Lattice parameter 'a'
        structure: Crystal structure ('bcc', 'fcc', 'hcp')
        c_over_a: c/a ratio for HCP (optional, defaults to ideal)

    Returns:
        Tuple of (nn1, nn2, nn3) distances
    """
    structure = structure.lower() if isinstance(structure, str) else structure

    if structure == 'hcp':
        a = lattice_const
        if c_over_a is None:
            c_over_a = HCP_IDEAL_C_OVER_A
        c = a * c_over_a

        nn1 = a  # In-plane nearest neighbor
        nn2_inplane = a * math.sqrt(3)
        nn2_interlayer = math.sqrt(a**2/3 + c**2/4)
        nn2 = min(nn2_inplane, nn2_interlayer)
        nn3 = math.sqrt(a**2/3 + c**2/4)
        return (nn1, nn2, nn3)

    nn1_mult, nn2_mult, nn3_mult = get_nn_multipliers(structure)
    return (
        lattice_const * nn1_mult,
        lattice_const * nn2_mult,
        lattice_const * nn3_mult
    )


def get_disttol_multiplier(structure):
    """Get distance tolerance multiplier."""
    structure = structure.lower() if isinstance(structure, str) else structure
    return DISTTOL_MULTIPLIERS.get(structure, BCC_DISTTOL_MULT)


def get_distance_tolerances(cascade):
    """Get distance tolerances from cascade data."""
    lattice_const = cascade['lat_param']
    structure = get_structure(cascade)
    disttol_mult = get_disttol_multiplier(structure)
    return {
        'distTol': lattice_const * disttol_mult,
        'tolPar': lattice_const * TOLPAR_MULT,
    }


def get_angular_tolerances(structure=None):
    """Get angular tolerances for a given structure."""
    if structure is None:
        return DEFAULT_ANGULAR_TOLERANCES.copy()
    structure = structure.lower() if isinstance(structure, str) else structure
    return ANGULAR_TOLERANCES.get(structure, DEFAULT_ANGULAR_TOLERANCES).copy()


def get_threshold_factor(structure):
    """Get threshold factor for interstitial detection."""
    structure = structure.lower() if isinstance(structure, str) else structure
    return THRESHOLD_FACTORS.get(structure, DEFAULT_THRESHOLD_FACTOR)


def get_habit_planes(structure):
    """Get habit plane definitions for a given structure."""
    structure = structure.lower() if isinstance(structure, str) else structure
    return HABIT_PLANES.get(structure, HABIT_PLANES['bcc'])


def get_hcp_slip_systems():
    """Get HCP slip system definitions."""
    return HCP_SLIP_SYSTEMS.copy()


def is_hcp(structure):
    """Check if structure is HCP."""
    if isinstance(structure, dict):
        structure = get_structure(structure)
    return structure.lower() == 'hcp' if isinstance(structure, str) else False


def get_surface_neigh_limit(structure, verdict=None):
    """
    Get the surface neighbor limit for border/bulk line segregation.

    Lines with fewer than this many neighbors are classified as border lines.
    Lines with this many or more neighbors are classified as bulk lines.

    Args:
        structure: Crystal structure ('bcc', 'fcc', 'hcp') or cascade dict
        verdict: Orientation/family identifier
                 - For BCC/FCC: integer (1, 2, 3, etc.)
                 - For HCP: string ('<a>', '<c>', '<c+a>')
                 - If None, returns the default for that structure

    Returns:
        int: Surface neighbor limit threshold

    Examples:
        >>> get_surface_neigh_limit('hcp', '<a>')
        4
        >>> get_surface_neigh_limit('hcp', '<c+a>')
        5
        >>> get_surface_neigh_limit('bcc', 3)
        5
    """
    # Handle cascade dict
    if isinstance(structure, dict):
        structure = get_structure(structure)

    structure = structure.lower() if isinstance(structure, str) else structure

    if structure not in SURFACE_NEIGH_LIMITS:
        logger.warning(f"Warning: Unknown structure '{structure}' for surface neighbor limits, defaulting to 4")
        return 4

    limits = SURFACE_NEIGH_LIMITS[structure]

    if verdict is None:
        return limits.get('default', 4)

    # Look up the verdict-specific limit, fall back to default
    return limits.get(verdict, limits.get('default', 4))
