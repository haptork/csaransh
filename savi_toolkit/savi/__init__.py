"""
SaVi (Samuh Venudar) dislocation analysis package for anuvikar.

This package provides tools for analyzing dislocations and defect morphology in cascade data.
"""

from .config import MAX_LINES, DEFAULT_METHOD, DEFAULT_LOW_MEMORY
from .crystal_constants import (
    get_structure,
    get_nn_distances,
    get_nn_distances_from_params,
    get_nn_multipliers,
    get_distance_tolerances,
    get_angular_tolerances,
    get_threshold_factor,
    get_habit_planes,
)
from .analysis import (
    bhransha_vivechan,
    vivechana_pravaha,
    run_ml_stage,
)
from .geo import Point, Line, Plane, use_degrees, abs2
from .lines_misc import forceAlign
from .utils import makeSerializable, linesSizes, getTotalLines, makeLatticeGroups
from .visualization import plotDefectLoop, plotDefectLoopLines, plot_segment_character_analysis
from .habit_plane import calculate_habit_plane, analyze_loop_with_habit_plane
from .habit_plane_utils import ( print_habit_plane_analysis,
    get_habit_plane_dataframe,
    plot_habit_plane_distribution
)
from .habit_plane_viz import (
    get_habit_plane_info,
    plot_habit_plane_interactive,
    plot_all_habit_planes
)
from .quick_habit_plot import plot_habit_plane_quick
from .loop_visualization import visualize_loop_character_distribution, plot_tangent_vectors_3d
from .easy import process_json, process_xyz
from .material_presets import PRESETS as MATERIAL_PRESETS
from .utils import Profiler, convert_numpy_types, parse_indices

__all__ = [
    'bhransha_vivechan',
    'run_ml_stage',
    'vivechana_pravaha',
    'Point', 'Line', 'Plane',
    'use_degrees', 'abs2', 'forceAlign',
    'makeSerializable', 'linesSizes', 'getTotalLines',
    'makeLatticeGroups',
    'plotDefectLoop', 'plotDefectLoopLines', 'plot_segment_character_analysis',
    'MAX_LINES', 'DEFAULT_METHOD', 'DEFAULT_LOW_MEMORY',
    # crystal constants utilities
    'get_structure',
    'get_nn_distances',
    'get_nn_distances_from_params',
    'get_nn_multipliers',
    'get_distance_tolerances',
    'get_angular_tolerances',
    'get_threshold_factor',
    'get_habit_planes',
    # habit plane related functions
    'calculate_habit_plane',
    'analyze_loop_with_habit_plane',
    'print_habit_plane_analysis',
    'get_habit_plane_dataframe',
    'get_habit_plane_info',
    'plot_habit_plane_interactive',
    'plot_all_habit_planes',
    'plot_habit_plane_quick',
    'visualize_loop_character_distribution',
    'plot_tangent_vectors_3d',
    'plot_habit_plane_distribution',
    # high-level API
    'process_json',
    'process_xyz',
    'MATERIAL_PRESETS',
    'Profiler',
    'convert_numpy_types',
    'parse_indices',
]
