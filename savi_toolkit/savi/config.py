"""
Configuration and constants for the SaVi dislocation analysis module.
"""
import math
import logging
import warnings
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')

# Constants and mappings
orientName = {
    0:'', 1:'100', 2:'110', 3: '111', 4: '112', 5: '221',
    '<a>': 'a', '<c>': 'c', '<c+a>': 'c+a',
    '100': '100', '110': '110', '111': '111', '112': '112', '221': '221',
    'mixed': 'mixed'
}
nameNums = {'parallel': 1, 'ring': 2, 'parallelAndRing': 3, 'other': 4}

# Path configuration is imported from geo in the actual usage

# Configuration options (can be overridden)
MAX_LINES = 20000  # Maximum lines to process
DEFAULT_METHOD = "auto"  # standard | fast | fast2 | gpu | cuda | kdtree | auto
DEFAULT_LOW_MEMORY = False  # Whether to use float16 (True) or float32 (False)

# For method="auto": per-cluster, use the dense numba backend (fast2) below this
# many lines and the sub-quadratic KD-tree backend at/above it. fast2 wins at
# small n (numba SIMD, no tree-build overhead); kdtree wins at large n (O(n log n)
# time, O(n) memory vs fast2's dense O(n^2)). The crossover is MACHINE-dependent
# — a box with wider vectorization keeps fast2 ahead to larger n, so raise this.
# Calibrate on your hardware with examples/calibrate_backend.py and set
# savi_process_params.auto_crossover_n (or override this constant).
AUTO_CROSSOVER_N = 400

# Angular units
angular_unit = 180.0/math.pi
debug = False

# Importing numba conditionally (for fast and fast2 methods)
try:
    from numba import njit, prange, cuda
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    logger.info("Numba not available. Fast methods will fall back to standard implementation.")

# Importing GPU libraries conditionally
HAS_CUPY = False
HAS_CUDA = False
try:
    import cupy as cp
    HAS_CUPY = True
    try:
        from numba import cuda
        HAS_CUDA = True
    except ImportError:
        logger.info("CUDA not available. GPU acceleration will fall back to CuPy-only implementation.")
except ImportError:
    logger.info("CuPy not available. GPU methods will fall back to CPU implementation.")

# Crystal structure definitions
CRYSTAL_STRUCTURES = ['fcc', 'bcc', 'hcp']
DEFAULT_CRYSTAL_STRUCTURE = 'fcc'

# Import crystal constants for convenience
from .crystal_constants import (
    get_structure,
    get_nn_distances,
    get_nn_distances_from_params,
    get_nn_multipliers,
    get_distance_tolerances,
    get_disttol_multiplier,
    get_angular_tolerances,
    get_threshold_factor,
    get_habit_planes,
    SUPPORTED_STRUCTURES,
    NN_MULTIPLIERS,
    DEFAULT_ANGULAR_TOLERANCES,
)

# Habit plane analysis parameters
HABIT_PLANE_ANGLE_TOLERANCE = 15.0  # degrees
HABIT_PLANE_MIN_LINE_LENGTH = 0.5   # Angstroms
HABIT_PLANE_FILTER_OUTLIERS = True
