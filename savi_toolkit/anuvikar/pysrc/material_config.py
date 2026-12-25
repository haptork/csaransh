"""
YAML Configuration Support for SaVi HCP Extension.

This module provides optional YAML-based configuration for overriding
default crystallographic planes and direction families.

Usage:
    from pysrc.material_config import load_material_config
    
    # Load from YAML file
    config = load_material_config('config_zr.yaml')
    
    # Or use defaults
    config = get_default_config('hcp')
"""
import os
from typing import Dict, Any, Optional, List, Tuple

# Try to import PyYAML, fall back gracefully if not available
try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
    yaml = None


# =============================================================================
# Default Configurations
# =============================================================================

DEFAULT_HCP_CONFIG = {
    'material': {
        'name': 'Generic HCP',
        'structure': 'hcp',
        'lattice_constants': {
            'a': 3.23,  # Default to Zr
            'c': 5.15,
        }
    },
    'slip_systems': [
        {'name': 'Basal <a>', 'plane': [0, 0, 0, 1], 'burgers': [1, 1, -2, 0]},
        {'name': 'Prismatic <a>', 'plane': [1, 0, -1, 0], 'burgers': [1, 1, -2, 0]},
        {'name': 'Pyramidal I <a>', 'plane': [1, 0, -1, 1], 'burgers': [1, 1, -2, 0]},
        {'name': 'Pyramidal I <c+a>', 'plane': [1, 0, -1, 1], 'burgers': [1, 1, -2, 3]},
        {'name': 'Pyramidal II <c+a>', 'plane': [1, 1, -2, 2], 'burgers': [1, 1, -2, 3]},
    ],
    'habit_planes': [
        {'indices': [0, 0, 0, 1], 'family': '{0001}', 'type': 'basal'},
        {'indices': [1, 0, -1, 0], 'family': '{10-10}', 'type': 'prismatic'},
        {'indices': [1, 0, -1, 1], 'family': '{10-11}', 'type': 'pyramidal-I'},
        {'indices': [1, 1, -2, 2], 'family': '{11-22}', 'type': 'pyramidal-II'},
    ],
    'burgers_families': [
        {'indices': [1, 1, -2, 0], 'type': '<a>', 'magnitude_factor': 1/3},
        {'indices': [0, 0, 0, 1], 'type': '<c>', 'magnitude_factor': 1},
        {'indices': [1, 1, -2, 3], 'type': '<c+a>', 'magnitude_factor': 1/3},
    ],
    'analysis': {
        'tolerances': {
            'angle_deg': 5.0,
            'distance_rel': 0.15,
        },
        'forceAlign_miller_tol': 20,  # degrees, looser for HCP
    }
}

DEFAULT_BCC_CONFIG = {
    'material': {
        'name': 'Generic BCC',
        'structure': 'bcc',
        'lattice_constants': {
            'a': 2.87,  # Default to Fe
        }
    },
    'slip_systems': [
        {'name': '{110}<111>', 'plane': [1, 1, 0], 'burgers': [1, 1, 1]},
        {'name': '{112}<111>', 'plane': [1, 1, 2], 'burgers': [1, 1, 1]},
        {'name': '{123}<111>', 'plane': [1, 2, 3], 'burgers': [1, 1, 1]},
    ],
    'habit_planes': [
        {'indices': [1, 1, 0], 'family': '{110}', 'type': 'close-packed'},
        {'indices': [1, 0, 0], 'family': '{100}', 'type': 'cube'},
        {'indices': [1, 1, 2], 'family': '{112}', 'type': 'other'},
        {'indices': [1, 1, 1], 'family': '{111}', 'type': 'other'},
    ],
    'burgers_families': [
        {'indices': [1, 1, 1], 'type': '<111>', 'magnitude_factor': 0.5},
    ],
    'analysis': {
        'tolerances': {
            'angle_deg': 5.0,
            'distance_rel': 0.10,
        },
        'forceAlign_miller_tol': 18,  # degrees
    }
}

DEFAULT_FCC_CONFIG = {
    'material': {
        'name': 'Generic FCC',
        'structure': 'fcc',
        'lattice_constants': {
            'a': 3.61,  # Default to Cu
        }
    },
    'slip_systems': [
        {'name': '{111}<110>', 'plane': [1, 1, 1], 'burgers': [1, 1, 0]},
    ],
    'habit_planes': [
        {'indices': [1, 1, 1], 'family': '{111}', 'type': 'close-packed'},
        {'indices': [1, 0, 0], 'family': '{100}', 'type': 'cube'},
        {'indices': [1, 1, 0], 'family': '{110}', 'type': 'dodecahedral'},
        {'indices': [1, 1, 2], 'family': '{112}', 'type': 'other'},
    ],
    'burgers_families': [
        {'indices': [1, 1, 0], 'type': '<110>', 'magnitude_factor': 0.5},
    ],
    'analysis': {
        'tolerances': {
            'angle_deg': 5.0,
            'distance_rel': 0.10,
        },
        'forceAlign_miller_tol': 18,  # degrees
    }
}

# Pre-defined material configurations
MATERIAL_CONFIGS = {
    'Ti': {
        **DEFAULT_HCP_CONFIG,
        'material': {
            'name': 'Titanium',
            'structure': 'hcp',
            'lattice_constants': {'a': 2.95, 'c': 4.686},
        }
    },
    'Zr': {
        **DEFAULT_HCP_CONFIG,
        'material': {
            'name': 'Zirconium',
            'structure': 'hcp',
            'lattice_constants': {'a': 3.23, 'c': 5.15},
        }
    },
    'Mg': {
        **DEFAULT_HCP_CONFIG,
        'material': {
            'name': 'Magnesium',
            'structure': 'hcp',
            'lattice_constants': {'a': 3.21, 'c': 5.21},
        }
    },
    'Fe': {
        **DEFAULT_BCC_CONFIG,
        'material': {
            'name': 'Iron',
            'structure': 'bcc',
            'lattice_constants': {'a': 2.87},
        }
    },
    'W': {
        **DEFAULT_BCC_CONFIG,
        'material': {
            'name': 'Tungsten',
            'structure': 'bcc',
            'lattice_constants': {'a': 3.16},
        }
    },
    'Cu': {
        **DEFAULT_FCC_CONFIG,
        'material': {
            'name': 'Copper',
            'structure': 'fcc',
            'lattice_constants': {'a': 3.61},
        }
    },
}


# =============================================================================
# Configuration Loading Functions
# =============================================================================

def get_default_config(structure: str = 'hcp') -> Dict[str, Any]:
    """
    Get the default configuration for a crystal structure.
    
    Args:
        structure: Crystal structure ('hcp', 'bcc', 'fcc')
        
    Returns:
        Configuration dictionary
    """
    structure = structure.lower()
    if structure == 'hcp':
        return DEFAULT_HCP_CONFIG.copy()
    elif structure == 'bcc':
        return DEFAULT_BCC_CONFIG.copy()
    elif structure == 'fcc':
        return DEFAULT_FCC_CONFIG.copy()
    else:
        raise ValueError(f"Unknown structure: {structure}")


def get_material_config(material: str) -> Dict[str, Any]:
    """
    Get the configuration for a known material.
    
    Args:
        material: Material symbol (e.g., 'Ti', 'Zr', 'Fe')
        
    Returns:
        Configuration dictionary
    """
    if material not in MATERIAL_CONFIGS:
        raise ValueError(f"Unknown material: {material}. "
                        f"Available: {list(MATERIAL_CONFIGS.keys())}")
    return MATERIAL_CONFIGS[material].copy()


def load_config_from_yaml(filepath: str) -> Dict[str, Any]:
    """
    Load configuration from a YAML file.
    
    Args:
        filepath: Path to YAML configuration file
        
    Returns:
        Configuration dictionary
        
    Raises:
        ImportError: If PyYAML is not installed
        FileNotFoundError: If file doesn't exist
    """
    if not YAML_AVAILABLE:
        raise ImportError(
            "PyYAML is required for YAML configuration. "
            "Install with: pip install pyyaml"
        )
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Configuration file not found: {filepath}")
    
    with open(filepath, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def load_material_config(source: str) -> Dict[str, Any]:
    """
    Load material configuration from either a material name or YAML file.
    
    Args:
        source: Either a material symbol ('Ti', 'Zr') or path to YAML file
        
    Returns:
        Configuration dictionary
    """
    # Check if it's a file path
    if source.endswith('.yaml') or source.endswith('.yml') or os.path.exists(source):
        return load_config_from_yaml(source)
    
    # Check if it's a known material
    if source in MATERIAL_CONFIGS:
        return get_material_config(source)
    
    # Unknown - try as structure type
    try:
        return get_default_config(source)
    except ValueError:
        raise ValueError(
            f"Unknown configuration source: {source}. "
            f"Provide a material name ({list(MATERIAL_CONFIGS.keys())}), "
            f"structure type ('hcp', 'bcc', 'fcc'), or path to YAML file."
        )


def merge_config(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge override configuration into base configuration.
    
    Allows partial override - only specified keys are replaced.
    
    Args:
        base: Base configuration dictionary
        override: Override values
        
    Returns:
        Merged configuration
    """
    result = base.copy()
    
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = value
    
    return result


# =============================================================================
# Configuration Application
# =============================================================================

def apply_config_to_cascade(cascade: Dict[str, Any], config: Dict[str, Any]) -> None:
    """
    Apply configuration to a cascade dictionary.
    
    Modifies cascade in-place with configuration values.
    
    Args:
        cascade: Cascade data dictionary
        config: Configuration dictionary
    """
    # Apply material settings
    if 'material' in config:
        mat = config['material']
        if 'structure' in mat:
            cascade['structure'] = mat['structure']
        if 'lattice_constants' in mat:
            lc = mat['lattice_constants']
            if 'a' in lc:
                cascade['latticeConst'] = lc['a']
            if 'c' in lc:
                cascade['c'] = lc['c']
    
    # Store custom habit planes if provided
    if 'habit_planes' in config:
        cascade['custom_habit_planes'] = config['habit_planes']
    
    # Store custom burgers families if provided
    if 'burgers_families' in config:
        cascade['custom_burgers_families'] = config['burgers_families']
    
    # Store analysis tolerances if provided
    if 'analysis' in config:
        cascade['analysis_config'] = config['analysis']


def get_habit_planes_from_config(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extract habit plane definitions from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        List of habit plane definitions
    """
    return config.get('habit_planes', [])


def get_burgers_families_from_config(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extract Burgers vector family definitions from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        List of Burgers vector family definitions
    """
    return config.get('burgers_families', [])


# =============================================================================
# Example YAML Template Generator
# =============================================================================

def generate_example_yaml(structure: str = 'hcp', filepath: Optional[str] = None) -> str:
    """
    Generate an example YAML configuration file.
    
    Args:
        structure: Crystal structure to generate example for
        filepath: Optional path to save the file
        
    Returns:
        YAML content as string
    """
    if not YAML_AVAILABLE:
        # Generate manually without PyYAML
        content = f'''# SaVi Configuration File for {structure.upper()}
# This file can be used to override default crystallographic settings

material:
  name: "Custom {structure.upper()} Material"
  structure: "{structure}"
  lattice_constants:
    a: 3.23  # Å
'''
        if structure == 'hcp':
            content += '''    c: 5.15  # Å

# Custom habit planes (Miller-Bravais indices for HCP)
habit_planes:
  - indices: [0, 0, 0, 1]
    family: "{0001}"
    type: "basal"
  - indices: [1, 0, -1, 0]
    family: "{10-10}"
    type: "prismatic"
  - indices: [1, 0, -1, 1]
    family: "{10-11}"
    type: "pyramidal-I"

# Custom Burgers vector families
burgers_families:
  - indices: [1, 1, -2, 0]
    type: "<a>"
    magnitude_factor: 0.333
  - indices: [0, 0, 0, 1]
    type: "<c>"
    magnitude_factor: 1.0
  - indices: [1, 1, -2, 3]
    type: "<c+a>"
    magnitude_factor: 0.333

analysis:
  tolerances:
    angle_deg: 5.0
    distance_rel: 0.15
  forceAlign_miller_tol: 20
'''
    else:
        yaml_content = yaml.dump(get_default_config(structure), default_flow_style=False, sort_keys=False)
        content = f"# SaVi Configuration File for {structure.upper()}\n\n{yaml_content}"
    
    if filepath:
        with open(filepath, 'w') as f:
            f.write(content)
    
    return content
