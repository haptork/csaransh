#!/usr/bin/env python3
"""
Export cascade pickle data to JSON format for Three.js visualization.

Usage:
    # Using micromamba savi environment:
    micromamba run -n savi python cascade_to_json.py input.pickle -o output.json
    
    # Or as module:
    from cascade_to_json import export_cascade_for_threejs
    export_cascade_for_threejs(cascade_dict, 'output.json')
"""
import logging

import json
import pickle
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional
from .utils import format_miller_indices, get_direction_family_description

logger = logging.getLogger(__name__)


def _cubic_family_from_vector(vec3):
    """Return cubic family label from a 3-index direction vector."""
    try:
        vals = tuple(sorted(abs(int(round(float(x)))) for x in vec3))
    except Exception:
        return 'mixed'
    if vals == (0, 0, 1):
        return '100'
    if vals == (0, 1, 1):
        return '110'
    if vals == (1, 1, 1):
        return '111'
    if vals == (1, 1, 2):
        return '112'
    if vals == (1, 2, 2):
        return '221'
    return 'mixed'

def get_display_info(orient_dict, structure):
    """Calculate display strings for a given orientation (no color computation)."""
    res = {
        'displayOrientation': 'unknown',
        'displayFamily': None,
        'displayDescription': None,
        'matchedDirection': None,
    }

    # Safe check for empty/None
    if orient_dict is None:
        return res
    if isinstance(orient_dict, (list, np.ndarray)) and len(orient_dict) == 0:
        return res
    if isinstance(orient_dict, dict) and not orient_dict:
        return res

    # Handle case where orient_dict is not a dictionary (e.g., numpy array or other object)
    if not isinstance(orient_dict, dict):
         if structure == 'hcp' and isinstance(orient_dict, (list, tuple, np.ndarray)) and len(orient_dict) == 4:
             # It's a 4-index Miller-Bravais list
             from .utils import format_miller_indices, get_hcp_direction_family, get_direction_family_description
             type4 = [int(x) for x in orient_dict]
             type4_str = format_miller_indices(type4, 'hcp')
             family = get_hcp_direction_family(type4)
             family_desc = get_direction_family_description(None, family)

             res['displayOrientation'] = type4_str
             res['displayFamily'] = family
             res['displayDescription'] = family_desc
             return res

         # Handle 3-index notation for BCC/FCC (e.g., [1, 1, 1])
         if structure in ['bcc', 'fcc'] and isinstance(orient_dict, (list, tuple, np.ndarray)) and len(orient_dict) == 3:
             # Calculate sum of absolute values or use direct mapping if simple vector
             vec = [abs(float(x)) for x in orient_dict]
             # Normalize to integers if possible (assuming simple miller indices like 1, 0, -1)
             vec_int = [int(round(x)) for x in vec]
             
             orient_str = _cubic_family_from_vector(vec_int)
             
             # Format family string (e.g., <111>)
             family_str = f'<{orient_str}>' if orient_str != 'mixed' else 'unknown'

             res['displayOrientation'] = orient_str
             res['displayFamily'] = orient_str # For cubic, family matches orientation usually (e.g. 111 family)
             
             return res
             
         return res

    if structure == 'hcp':
        type4 = orient_dict.get('type4')
        type4_str = orient_dict.get('type4_str')
        family = orient_dict.get('burgers_family')
        family_desc = orient_dict.get('family_description')
        matched_dir = orient_dict.get('matched_direction')

        if type4_str:
            res['displayOrientation'] = type4_str
        elif type4:
            res['displayOrientation'] = format_miller_indices(type4, 'hcp')

        res['displayFamily'] = family
        res['displayDescription'] = family_desc
        res['matchedDirection'] = matched_dir

    else:
        # BCC/FCC — prefer burgers_family (correctly set by forceAlign for all families
        # including <112>/<221>); fall back to legacy sum/dir encoding only when missing.
        orient_map = {1: '100', 2: '110', 3: '111', 4: '112', 5: '221'}
        orient_str = None

        # Primary: use burgers_family string directly
        bf = orient_dict.get('burgers_family')
        if bf and bf not in ('unknown', 'mixed', None):
            orient_str = bf

        # Legacy: sum-based encoding (only reliable for <100>/<110>/<111>)
        if not orient_str:
            orient_sum = orient_dict.get('sum', 0)
            orient_str = orient_map.get(orient_sum)

        # Last resort: 2-element dir tuple
        if not orient_str:
            raw_orient = orient_dict.get('dir')
            if isinstance(raw_orient, (list, tuple)) and len(raw_orient) >= 2:
                r_factor = np.rint(raw_orient[0])
                g_factor = np.rint(raw_orient[1])
                orient_sum = int(r_factor + g_factor) + 1
                orient_str = orient_map.get(orient_sum)

        if orient_str:
            res['displayOrientation'] = orient_str
            res['displayFamily'] = orient_str

    return res

def convert_numpy(obj: Any) -> Any:
    """Recursively convert numpy types to JSON-serializable Python types."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {str(k): convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_numpy(item) for item in obj]
    elif isinstance(obj, (set, frozenset)):
        # JSON has no set type; emit as a list (order is not meaningful for sets)
        return [convert_numpy(item) for item in obj]
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    else:
        # Try to convert to string as fallback
        return str(obj)


def extract_defects(cascade: Dict) -> List[Dict]:
    """Extract defect data from cascade coordinates."""
    defects = []
    coords = cascade.get('coords', [])
    extra_cols = cascade.get('extra_cols', [])
    structure = cascade.get('structure', 'bcc')
    cluster_sizes = cascade.get('cluster_sizes', {})
    
    sia_count = 0
    type_names = {1: 'Ni', 2: 'Fe', 3: 'Cr'}
    
    for idx, coord in enumerate(coords):
        if len(coord) < 6:
            continue
            
        x, y, z = coord[0], coord[1], coord[2]
        is_sia = coord[3] == 1
        cluster_label = coord[4]
        is_surviving = coord[5] == 1
        
        defect = {
            'x': float(x),
            'y': float(y),
            'z': float(z),
            'type': 'sia' if is_sia else 'vacancy',
            'clusterLabel': int(cluster_label),
            'isSurviving': is_surviving,
            'isBoundary': True,  # Default, updated below
        }
        if cluster_label >= 0:
            raw_cluster_size = cluster_sizes.get(str(cluster_label), cluster_sizes.get(cluster_label, 0))
            defect['clusterSize'] = abs(int(raw_cluster_size))
        
        # Add atom type info if available (primarily for SIAs in alloys)
        if is_sia and sia_count < len(extra_cols):
            extra = extra_cols[sia_count]
            if isinstance(extra, (list, np.ndarray)) and len(extra) >= 3:
                atom_type = int(extra[2])
                defect['atomType'] = atom_type
                defect['atomTypeName'] = type_names.get(atom_type, f'Type {atom_type}')
            sia_count += 1
        
        # Extended coordinate fields (from label_cascade_coordinates)
        if len(coord) >= 13:
            orient = coord[6]
            if isinstance(orient, dict):
                defect['orientation'] = convert_numpy(orient)

                # Calculate display info (no colors)
                disp_info = get_display_info(orient, structure)
                defect.update(disp_info)

            defect['morphology'] = coord[7] if coord[7] else None
            defect['componentType'] = coord[8] if len(coord) > 8 else None
            defect['isBoundary'] = bool(coord[9]) if len(coord) > 9 else True
            defect['componentSize'] = int(coord[12]) if len(coord) > 12 and coord[12] else 0
            if defect['type'] == 'vacancy' and defect['componentSize'] == 0 and defect.get('clusterSize', 0) > 0:
                defect['componentSize'] = defect['clusterSize']
            defect['isSignificant'] = bool(coord[11]) if len(coord) > 11 else False
            defect['loopIndex'] = int(coord[13]) if len(coord) > 13 and coord[13] is not None else -1
        
        support = cascade.get('hcp_point_support', {}).get(idx,
            cascade.get('hcp_point_support', {}).get(str(idx)))
        if str(structure).lower() == 'hcp' and support is not None:
            defect['contextIsSignificant'] = bool(support['context_is_significant'])
            defect['supportTiers'] = support['tiers']
        defects.append(defect)
    
    return defects


def _comp_label(v):
    """Integer component label, or the label string itself (cap-paired loops carry e.g. 'family_pair:0')."""
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return str(v)


_KEPT_AS_FOUND = {
    'no_single_full_parent': 'the contours as found, no single contour of the parent',
    'different_parent_translation': 'the contours as found, the one contour carries another translation',
    'open_or_winding_parent': 'the contours as found, the one cut winds through the cell',
    'depends_on_adopted_population': 'the contours as found, the count turns on atoms adopted from outside',
    'both_fit': 'the contours as found, both counts hold the atoms',
    'neither_fits': 'the contours as found, neither count holds the atoms',
}


def rim_drawn_as(budget: Dict) -> str:
    """What the atom budget of a population decided to draw, in words (shown in the viewer)."""
    dissociated = budget.get('dissociated') or {}
    if dissociated.get('reason') == 'overlapping_cuts_weak_parent_axis':
        return 'the measured rims of overlapping cuts'
    if dissociated.get('accepted'):
        return ('the partial loops of one parent loop' if dissociated.get('shown') == 'partials'
                else 'one parent loop of partial loops')
    if budget.get('decision') == 'parent':
        return 'one cut of the parent translation'
    if budget.get('decision') == 'sheets':
        return 'one loop per sheet'
    return _KEPT_AS_FOUND.get(budget.get('reason'), 'the contours as found')


def extract_loops(cascade: Dict) -> List[Dict]:
    """Extract dislocation loop data from cascade."""
    loops = _extract_loops_base(cascade)
    from .hcp_partial_network import network_drawing
    if network_drawing(cascade):
        # HD-005: in a cluster whose partial lines are drawn as measured, a contour of partial content is the
        # outline of its atoms: drawn faint, not counted (the measured lines carry the content).
        nets = {n['clusterId']: n for n in hcp_partial_networks_for_export(cascade, loops)}
        for loop in loops:
            net = nets.get(loop['clusterId'])
            if cascade.get('hcp_direct'):
                if 'hcp_partial_analysis' in cascade and not net and not loop.get('isChild'):
                    loop['networkOutline'] = dict(lines=0, counts='no supported direct model')
                    loop['displayDescription'] = 'Context only. No supported direct displacement fit in this cluster.'
                elif net and net['replaces_contours'] and not loop.get('isChild'):
                    loop['networkOutline'] = dict(lines=len(net['lines']), counts=net['counts'])
                    loop['displayDescription'] = 'Outline only. The displacement reconstruction carries this loop.'
                continue
            rim = next((r for r in (net or {}).get('parent_rims', []) if r['loop_index'] == loop['loopIndex']), None)
            if rim is not None and not loop.get('isChild'):
                # partial mode: the loop is reported as its measured partial lines (and as its own line where none runs)
                loop['networkOutline'] = dict(lines=len(net['lines']), counts=net['counts'], parent=True,
                                              covered=rim['covered'], own_length=rim['length'])
                loop['displayDescription'] = ' · '.join(filter(None, [
                    loop.get('displayDescription'),
                    'parent loop: counted as its measured partial lines'
                    + (f", and as its own line where none is measured ({rim['length']:.0f} A)" if rim['length'] else '')]))
                continue
            if net is None or loop.get('isChild') or not net.get('replaces_contours'):
                continue
            if loop['loopIndex'] in net.get('small_a_outlines', []):
                # an a contour of five atoms or fewer on lines with c content, no a line measured along it
                loop['networkOutline'] = dict(lines=len(net['lines']), counts=net['counts'], small_a=True)
                loop['displayDescription'] = ' · '.join(filter(None, [
                    loop.get('displayDescription'),
                    'outline of a few atoms on the measured lines with c content; no a line is measured along it']))
                continue
            if loop['loopIndex'] in net.get('a_rims_as_lines', []):
                # an a contour whose rim is a only over its measured a lines (lines with c content take the rest)
                loop['networkOutline'] = dict(lines=len(net['lines']), counts=net['counts'], a_rim=True)
                loop['displayDescription'] = ' · '.join(filter(None, [
                    loop.get('displayDescription'),
                    'outline of the atoms; its rim is an a line only where one is measured, lines with c content run '
                    'along the rest; the measured lines are counted']))
                continue
            # the contours the lines replace: those of partial content, and every other contour the statistics
            # count with c content (the same contours the lines were compared with), a standing parent apart
            # (it is counted as its own line wherever no measured line runs along it)
            if not _hcp_partial_contour(loop) and (loop['loopIndex'] in net.get('standing_loops', []) or not any(
                    _HCP_C_WEIGHT.get(f, 0.0) > 0 and v > 0 for f, v in _hcp_contour_content([loop]).items())):
                continue
            loop['networkOutline'] = dict(lines=len(net['lines']), counts=net['counts'])
            loop['displayDescription'] = ' · '.join(filter(None, [
                loop.get('displayDescription'), 'outline of the atoms; its partial lines are drawn and counted as measured']))
    return loops


def _extract_loops_base(cascade: Dict) -> List[Dict]:
    """The loops of a record for export, before the linked drawing (HD-005) marks which contours its lines replace."""
    loops = []
    
    structure = cascade.get('structure', 'bcc')
    
    if 'loops' not in cascade:
        return loops

    for cid, cluster_loops in cascade['loops'].items():
        for loop_data in cluster_loops:
            loop = {
                'loopIndex': loop_data.get('loop_index', len(loops)),
                'clusterId': str(cid),
                'points': convert_numpy(loop_data.get('points', [])),
                'orient': int(loop_data.get('orient', 0)) if loop_data.get('orient') is not None else 0,
                'length': float(loop_data.get('length', 0)),
                'isSignificant': bool(loop_data.get('is_significant', True)),
                'loopType': loop_data.get('loop_type', 'interstitial'),
                'lineSource': loop_data.get('line_source', 'triad'),
                'componentSize': int(loop_data.get('component_size', 0)) if loop_data.get('component_size') is not None else None,
                'compLabel': _comp_label(loop_data.get('comp_label')),
                'nSia': int(loop_data.get('n_sia', 0)) if loop_data.get('n_sia') is not None else None,
                'spansPbc': bool(loop_data.get('spans_pbc', False)),
                'pbcNetwork': bool(loop_data.get('pbc_network', False)),
            }

            # Determine display info with fallbacks
            orient_full = loop_data.get('orient_full')
            
            # Check if orient_full is valid (not empty dict/None, not empty array)
            has_orient_full = False
            if orient_full is not None:
                if isinstance(orient_full, (dict, list, np.ndarray)):
                    has_orient_full = len(orient_full) > 0
                else:
                    has_orient_full = bool(orient_full)

            # If orient_full is missing/empty, try to find it in linesData
            if not has_orient_full and 'lines' in cascade and cid in cascade['lines']:
                lines = cascade['lines'][cid].get('lines', [])
                if not lines:
                    lines = cascade['lines'][cid].get('linesT', [])
                if lines:
                    # Use the first line's forceAlign as a proxy for the loop family
                    fa = lines[0].get('forceAlign', {})
                    if fa:
                        orient_full = fa
                        has_orient_full = True
            
            # Calculate display info (no colors)
            if has_orient_full:
                disp_info = get_display_info(orient_full, structure)
                loop.update(disp_info)
            else:
                # Fallback based on simple integer orientation
                orient_val = loop['orient']
                orient_map = {1: '100', 2: '110', 3: '111', 4: '112', 5: '221'}
                orient_str = orient_map.get(orient_val, 'mixed')

                # Special HCP fallback
                if structure == 'hcp' and orient_val == 3:
                    orient_str = 'c+a'

                loop['displayOrientation'] = orient_str
            
            # Optional fields
            if str(structure).lower() == 'hcp' and 'context_is_significant' in loop_data:
                loop['contextIsSignificant'] = bool(loop_data['context_is_significant'])
                loop['sourceMemberCount'] = int(loop_data['source_member_count'])
                loop['complexTopology'] = loop_data['complex_topology']
                loop['supportRole'] = loop_data['support_role']
                loop['significanceDiagnostics'] = convert_numpy(loop_data['significance_diagnostics'])
            if 'glide_sides' in loop_data:
                loop['glideSides'] = convert_numpy(loop_data['glide_sides'])
            if loop_data.get('partial_spans'):
                # HCP partial spans measured on this loop (content, not loops)
                loop['partialSpans'] = [int(i) for i in loop_data['partial_spans']]
            if loop_data.get('stacking_patches'):
                loop['stackingPatches'] = [int(i) for i in loop_data['stacking_patches']]
            if 'rim_budget' in loop_data:
                loop['rimBudget'] = convert_numpy(dict(loop_data['rim_budget'],
                                                       rawDecision=loop_data['rim_budget'].get('decision'),
                                                       decision=rim_drawn_as(loop_data['rim_budget'])))
            if 'rim_surface' in loop_data:
                loop['rimSurface'] = convert_numpy(loop_data['rim_surface'])
            if 'net_excess' in loop_data:
                loop['netExcess'] = int(loop_data['net_excess'])
            if 'contour_diagnostics' in loop_data:
                loop['contourDiagnostics'] = convert_numpy(loop_data['contour_diagnostics'])
            if 'physical_perimeter_resolved' in loop_data:
                loop['physicalPerimeterResolved'] = bool(loop_data['physical_perimeter_resolved'])
            if 'diameter' in loop_data:
                loop['diameter'] = float(loop_data['diameter'])
            if 'circular_diameter' in loop_data:
                loop['diameter'] = float(loop_data['circular_diameter'])
            if 'max_diameter' in loop_data:
                loop['maxDiameter'] = float(loop_data['max_diameter'])
            if 'orient_full' in loop_data:
                loop['orientFull'] = convert_numpy(loop_data['orient_full'])
            if 'character_analysis' in loop_data:
                loop['characterAnalysis'] = convert_numpy(loop_data['character_analysis'])
            if 'burgers_type' in loop_data:
                loop['burgersType'] = loop_data.get('burgers_type')
            if 'burgers_coeff' in loop_data:
                loop['burgersCoeff'] = float(loop_data.get('burgers_coeff', 0.0))
            if 'burgers_magnitude' in loop_data:
                loop['burgersMagnitude'] = float(loop_data.get('burgers_magnitude', 0.0))
            if 'burgers_confidence' in loop_data:
                loop['burgersConfidence'] = float(loop_data.get('burgers_confidence', 0.0))
            if 'burgers_method' in loop_data:
                loop['burgersMethod'] = loop_data.get('burgers_method')
            if loop_data.get('burgers_likely'):
                # nearest family of a contour without a single Burgers vector, with its percentage (hcp_family_evidence)
                loop['burgersLikely'] = convert_numpy(loop_data['burgers_likely'])
            _ann = loop_data.get('burgers_annotation')
            if (not _ann and structure == 'hcp' and not loop_data.get('composite_child')
                    and loop_data.get('burgers_type') in ('undetermined', '||#')
                    and 'half-step' not in str(loop_data.get('burgers_name') or '')):
                # Older registered records can still contain the underlying member and pair estimates.
                from .composite_caps import reading_annotation
                _ann = reading_annotation(loop_data)
            if _ann:
                _camel = dict(nearest_parent='nearestParent', nonbasal_members='nonbasalMembers',
                              direct_members='directMembers', half_step_members='halfStepMembers',
                              pair_count='pairCount', pair_field_decisive='pairFieldDecisive',
                              in_plane_over_a='inPlaneOverA', standard_minimum='standardMinimum', read_as='readAs',
                              pair_parent='pairParent')
                loop['burgersAnnotation'] = convert_numpy({_camel.get(k, k): v for k, v in _ann.items()})

            if structure == 'hcp' and loop.get('burgersType') == 'undetermined':
                from .hcp_family_evidence import contour_class
                loop['burgersEvidenceClass'] = contour_class(_ann)

            if 'burgers_candidates' in loop_data:
                loop['burgersCandidates'] = loop_data['burgers_candidates']
                loop['burgersNote'] = loop_data.get('burgers_note')
                loop['lineAxisIndices'] = convert_numpy(loop_data.get('line_axis_indices'))

            # Habit plane display info
            if 'habit_plane' in loop_data:
                hp = loop_data['habit_plane']
                loop['habitPlane'] = convert_numpy(hp)
                if isinstance(hp, dict):
                    hp_family = hp.get('family', 'unknown')
                    hp_indices = hp.get('variant') or hp.get('indices')   # HCP: the matched plane of the family
                    if hp_indices:
                        from .utils import format_miller_indices
                        hp_str = format_miller_indices(hp_indices, structure)
                        loop['displayHabitPlane'] = f"{hp_family} {hp_str}"
                    else:
                        loop['displayHabitPlane'] = hp_family

            if 'coord_indices' in loop_data:
                loop['coordIndices'] = [int(i) for i in loop_data['coord_indices']]
            if 'composite' in loop_data:
                # one composite: its record (segments, children ids, content); `points` are its outline
                loop['composite'] = convert_numpy(loop_data['composite'])
                if structure == 'hcp' and loop['composite']:
                    from .hcp_family_evidence import segment_class, reading_family
                    if reading_family(loop_data.get('burgers_annotation')):
                        loop['composite']['reading_family'] = reading_family(loop_data['burgers_annotation'])
                    for seg in loop['composite'].get('segments', []):
                        if seg.get('cls') == 'unresolved':
                            seg['burgers_evidence_class'] = segment_class(seg, loop['composite'])
                    # lattice-scale display paths with shared junctions; points and lengths stay as measured
                    try:
                        from .hcp_display import smooth_composite
                        smooth_composite(loop['composite'], float(cascade.get('lat_param') or 0.0), cascade.get('box'))
                    except Exception as exc:                    # a display path must never stop an export
                        logger.warning(f"display path skipped for {cid}:{loop_data.get('loop_index')}: {exc}")
                loop['compositeId'] = f"{cid}:{loop_data.get('loop_index')}"
                # a half-step domain composite (hcp_layer_patches) carries its typed divisions as segments: the
                # fitted boundary and the contact pieces below would draw the same feature again
                typed = (loop_data['composite'] or {}).get('source') in ('layer_patch_domains', 'basal_axial_rim')
                # display annotation from the saved SIA axes (basal composites); never counted, no Burgers vector
                try:
                    from .hcp_direction_boundary import direction_boundary
                    boundary = None if typed else direction_boundary(cascade, cid, loop_data)
                    if boundary:
                        loop['composite']['directionBoundary'] = convert_numpy(boundary)
                except Exception as exc:                        # an annotation must never stop an export
                    logger.warning(f"direction boundary skipped for {cid}:{loop_data.get('loop_index')}: {exc}")
                # interfaces between half-step domains of the saved readings, with their <a> or p step; never counted
                try:
                    from .hcp_direction_boundary import half_step_interfaces
                    found = None if typed else half_step_interfaces(cascade, cid, loop_data)
                    if found:
                        loop['composite']['halfStepInterfaces'] = convert_numpy(found)
                except Exception as exc:
                    logger.warning(f"half-step interfaces skipped for {cid}:{loop_data.get('loop_index')}: {exc}")
            if 'composite_child' in loop_data:
                # a child segment stays an ordinary loop (every viewer draws it) with a parent reference;
                # statistics that honour isChild count it under its composite
                ch = loop_data['composite_child']
                loop['isChild'] = True
                loop['parentComposite'] = ch.get('parent_composite') or f"{ch.get('parent_cluster')}:{ch.get('parent_loop_index')}"
                loop['childRole'] = ch.get('role')
            if loop_data.get('layer_patch'):
                # HCP one-layer c/2+p loop: its half-step, the contour it came from, the column stacking
                loop['layerPatch'] = convert_numpy({k: v for k, v in loop_data['layer_patch'].items()
                                                    if k != 'replaced_composite'})
            if loop_data.get('layer_patches'):
                # the one-layer / two-layer test on this contour (hcp_layer_patches)
                loop['layerTest'] = convert_numpy(loop_data['layer_patches'])

            if loop_data.get('dissociated'):
                # the parent loop of a population read in pieces; the pieces are the partial loops of partial mode
                d = loop_data['dissociated']
                loop['dissociated'] = convert_numpy(dict(
                    parent=d['parent'], population=d['population'], impliedAtoms=d['implied_atoms'],
                    allowanceAtoms=d['allowance_atoms'], spreadAlongB=d['spread_along_b_A'],
                    pieces=[dict(burgersType=p.get('burgers_type'), name=p.get('burgers_name'), nSia=p.get('n_sia'),
                                 length=p.get('length'), points=p.get('points')) for p in d['pieces']]))
                loop['displayDescription'] = ' · '.join(filter(None, [
                    loop.get('displayDescription'),
                    f"parent loop of {len(d['pieces'])} partial loops on separate basal layers "
                    f"({d['population']} interstitials; the cut holds {d['implied_atoms']:.0f})"]))
            if loop_data.get('partial_of'):
                loop['partialOf'] = convert_numpy(loop_data['partial_of'])
                po = loop_data['partial_of']
                loop['displayDescription'] = ' · '.join(filter(None, [
                    loop.get('displayDescription'),
                    f"partial loop, one of {po['pieces']} of a dissociated {po['burgers_type']} loop "
                    f"({po['length']:.0f} A, {po['population']} interstitials)"]))
            if loop_data.get('pieces_net'):
                # HD-003, HD-005: what the pieces of this population name as their parent. One short sentence for
                # the tooltip's detail rows; every number is in loop['piecesNet'].
                pn = loop_data['pieces_net']
                loop['piecesNet'] = convert_numpy(pn)

                def _fam(label):
                    return 'c+a' if str(label).startswith('<c+a>') else 'c' if label == '<c>' else str(label)

                def _var(label):        # the variant itself, where two c+a directions must be told apart
                    return str(label).replace('<', '').replace('>', '')
                why = pn.get('why')
                share = f"{pn['decisive_interstitials']} of {pn.get('counted_interstitials', pn['decisive_interstitials'])} interstitials"
                bcv = ', '.join(_var(k) for k, _ in sorted((pn.get('bond_classes') or {}).items(), key=lambda kv: -kv[1]))
                if why == 'parent':
                    note = f"pieces name parent {_fam(pn.get('parent'))} (pair fields and bond classes agree; {share})"
                else:
                    cause = {
                        'no_decisive_piece': 'no piece has a decisive pair field',
                        'no_majority': 'their pair fields name no two-thirds majority',
                        'bond_classes_disagree': f"pair fields {_var(pn.get('majority'))}, bond classes {bcv}",
                        'no_bond_classes': f"pair fields {_var(pn.get('majority'))}, no bond-class estimate",
                        'one_sheet': f"{_var(pn.get('majority'))} on one sheet only",
                        'coverage': f"{_var(pn.get('majority'))} on {pn.get('share', 0):.0%} of the interstitials",
                        'not_a_c_parent': f"{_var(pn.get('majority'))} is not a c or c+a parent",
                    }.get(why, str(why))
                    note = f"pieces name no parent ({cause}; {share})"
                loop['displayDescription'] = ' · '.join(filter(None, [loop.get('displayDescription'), note]))
            if (loop_data.get('composite_child') or {}).get('role') == 'tube_wall':
                ch = loop_data['composite_child']
                loop['displayDescription'] = ' · '.join(filter(None, [
                    loop.get('displayDescription'),
                    f"wall of the fault tube, attached to loop {ch.get('parent_loop_index')} "
                    f"({float(ch.get('distance_A') or 0):.1f} A away); not counted"]))
            if loop_data.get('small_unread'):
                loop['smallUnread'] = convert_numpy(loop_data['small_unread'])
                su = loop_data['small_unread']
                loop['displayDescription'] = ' · '.join(filter(None, [
                    loop.get('displayDescription'),
                    f"{su['interstitials']} atoms: fewer than the two basal layers of a {su['read_as']} loop; not counted"
                    if su.get('reason') == 'fewer atoms than two layers' else
                    f"{su['interstitials']} atoms fill a circle of {su['circle_A']:.1f} A, the outline is "
                    f"{su['length_A']:.1f} A: not a {su['read_as']} loop; not counted"
                    if su.get('reason') == 'outline longer than its atoms can fill' else
                    f"{su['interstitials']} atoms and nothing measured on its rim; not counted"]))
            if loop_data.get('basal_shear'):
                bs = loop_data['basal_shear']
                loop['basalShear'] = convert_numpy(bs)
                par = bs.get('parent')
                loop['displayDescription'] = ' · '.join(filter(None, [
                    loop.get('displayDescription'),
                    f"basal fault outline (p): its plane is {bs['plane_from_basal_deg']:.0f} deg from basal, so the <a> of its "
                    f"members lies in the outline" + (
                        f"; a partial of the {par['burgers_type']} loop of its cluster ({par['length']:.0f} A)"
                        + (", counted with that loop" if par.get('shown') == 'parent' else '') if par else '; a lone partial loop')]))
            # HCP: do the saved line axes behind this contour share a direction? (a loop needs collective displacement)
            try:
                from .hcp_collective import collective_displacement
                # the analysis stores the record; records saved before the rule get the same one here
                collective = loop_data.get('collective') or collective_displacement(cascade, cid, loop_data)
                if collective:
                    loop['collective'] = convert_numpy(collective)
            except Exception as exc:                            # a diagnostic must never stop an export
                logger.warning(f"collective displacement skipped for {cid}:{loop_data.get('loop_index')}: {exc}")

            role = loop_data.get('hcp_composite_role')
            if role == 'member':
                loop.update(isChild=True, parentComposite=loop_data['hcp_composite_id'], childRole='component geometry')
            elif role == 'envelope':
                loop.update(compositeId=loop_data['hcp_composite_id'], displayOrientation='composite')
            loops.append(loop)
    return loops


def extract_lines(cascade: Dict) -> List[Dict]:
    """Extract dislocation line data from cascade."""
    lines = []
    coords = cascade.get('coords', [])
    box_size = cascade.get('box', [100, 100, 100])
    structure = cascade.get('structure', 'bcc')
    
    # Helper to process line orientation
    def add_line_display_info(line_dict, orient_data, force_align=None):
        if force_align:
             disp_info = get_display_info(force_align, structure)
             line_dict.update(disp_info)
        elif orient_data:
             # Handle tuple orientation for free lines
             if isinstance(orient_data, (list, tuple)) and len(orient_data) >= 2:
                  r = round(orient_data[0])
                  g = round(orient_data[1])
                  s = int(r + g) + 1
                  orient_map = {1: '100', 2: '110', 3: '111', 4: '112', 5: '221'}
                  o_str = orient_map.get(s, 'mixed')
                  line_dict['displayOrientation'] = o_str

    # Extract free lines from siavenu
    if 'n_free_sia' in cascade:
        for line_data in cascade['n_free_sia']:
            if len(line_data) < 2:
                continue
            indices, orient = line_data[0], line_data[1]
            if len(indices) < 2:
                continue
            
            points = [[float(coords[idx][0]), float(coords[idx][1]), float(coords[idx][2])] 
                     for idx in indices if 0 <= idx < len(coords)]
            
            if len(points) < 2:
                continue
                
            line = {
                'lineType': 'free',
                'mainPoints': points,
            }
            
            if isinstance(orient, dict):
                line['forceAlign'] = convert_numpy(orient)
                add_line_display_info(line, None, orient)
            elif isinstance(orient, tuple) and len(orient) >= 2:
                line['orient'] = [float(orient[0]), float(orient[1]), float(orient[2]) if len(orient) > 2 else 0]
                add_line_display_info(line, orient)
            
            lines.append(line)
    
    # Extract cluster lines from savi venu data
    if 'savi' in cascade:
        for cid, savi_data in cascade['savi'].items():
            if 'venu' not in savi_data:
                continue
            venu = savi_data['venu']
            
            # Main lines
            for line_data in venu.get('lines', []):
                main_indices = line_data.get('main', [])
                if len(main_indices) < 2:
                    continue
                
                points = [[float(coords[idx][0]), float(coords[idx][1]), float(coords[idx][2])] 
                         for idx in main_indices if isinstance(idx, (int, np.integer)) and 0 <= idx < len(coords)]
                
                if len(points) < 2:
                    continue
                
                line = {
                    'lineType': 'main',
                    'clusterId': str(cid),
                    'mainPoints': points,
                    'lineSource': line_data.get('lineSource', 'triad'),
                    'defectCount': int(line_data.get('defectCount', 0)),
                }
                
                # Sub-line points
                sub_indices = line_data.get('sub', [])
                if sub_indices and len(sub_indices) >= 2:
                    sub_points = [[float(coords[idx][0]), float(coords[idx][1]), float(coords[idx][2])] 
                                 for idx in sub_indices if isinstance(idx, (int, np.integer)) and 0 <= idx < len(coords)]
                    if len(sub_points) >= 2:
                        line['subPoints'] = sub_points
                
                # Orientation
                orient = line_data.get('orient')
                if orient is not None:
                    line['orient'] = convert_numpy(orient) if hasattr(orient, '__iter__') else float(orient)
                
                # ForceAlign (HCP direction info)
                force_align = line_data.get('forceAlign', {})
                if force_align:
                    line['forceAlign'] = convert_numpy(force_align)
                
                add_line_display_info(line, orient, force_align)
                lines.append(line)
            
            # Threshold lines
            for line_data in venu.get('linesT', []):
                main_indices = line_data.get('main', [])
                if len(main_indices) < 2:
                    continue
                
                points = [[float(coords[idx][0]), float(coords[idx][1]), float(coords[idx][2])] 
                         for idx in main_indices if isinstance(idx, (int, np.integer)) and 0 <= idx < len(coords)]
                
                if len(points) >= 2:
                    orient = line_data.get('orient')
                    line = {
                        'lineType': 'threshold',
                        'clusterId': str(cid),
                        'mainPoints': points,
                        'forceAlign': convert_numpy(line_data.get('forceAlign', {})),
                        'lineSource': line_data.get('lineSource', 'threshold'),
                        'defectCount': int(line_data.get('defectCount', 0)),
                    }
                    if orient is not None:
                        line['orient'] = convert_numpy(orient) if hasattr(orient, '__iter__') else float(orient)
                    add_line_display_info(line, orient, line['forceAlign'])
                    lines.append(line)
    
    for span in (cascade.get('hcp_loop_analysis') or {}).get('full_basal_spans', []):
        lines.append(dict(lineType='free', lineSource='hcp_full_basal', closed=False,
                          mainPoints=span['points'], length=span['length'], burgersType=span['burgers_type'],
                          displayOrientation=span['burgers_type'], burgersVector=span['burgers_vector'],
                          displayDescription='Field-verified open basal span',
                          clusterId=str(span['cluster_id']) if span['cluster_id'] is not None else None))
    # Each branch retains its candidate geometry. Corroboration records carry
    # the field-supported sub-polylines separately from the full track.
    from .hcp_partial_network import network_drawing
    if structure.lower() == 'hcp' and network_drawing(cascade):
        lines += _hcp_network_lines(cascade)
    elif structure.lower() == 'hcp':
        analysis = cascade.get('hcp_partial_analysis') or {}
        # A partial measured on a loop's rim is drawn where the rim model places it: one position per rim cell
        # (hcp_partial_rims). Its measured stations stay in 'measuredPoints'. A measured path that the model
        # pools into another partial is that same line and is not drawn a second time.
        placed, pooled = _hcp_placed_partials(cascade)
        for branch in analysis.get('branches', []):
            points = np.asarray(branch.get('points', []), dtype=float)
            vector = np.asarray(branch.get('burgers_vector', []), dtype=float)
            if ((branch.get('closed') is not False and branch.get('method') != 'reciprocal_bond_circuits') or points.ndim != 2 or
                    points.shape[1] != 3 or len(points) < 2 or vector.shape != (3,) or
                    not np.isfinite(points).all() or not np.isfinite(vector).all()):
                continue
            if branch.get('line_id') in pooled:
                continue
            family = branch.get('burgers_type') or branch.get('kind', 'partial')
            model = placed.get(branch.get('line_id'))
            if model is not None:
                measured = points
                points = np.asarray(model['points'], dtype=float)
            lines.append({
                'lineType': 'free',
                'lineSource': 'hcp_partial',
                **({'closed': branch['closed'], 'measurementMethod': branch['method'],
                    'bondCircuitCount': len(branch['bond_circuits']),
                    'bondPhaseWitness': convert_numpy(branch.get('phase_witness'))}
                   if branch.get('method') == 'reciprocal_bond_circuits' else {}),
                **({'rimModel': {k: convert_numpy(v) for k, v in model.items() if k != 'points'},
                    'measuredPoints': measured.tolist(), 'closed': bool(model['closed']),
                    'length': float(model['length'])} if model is not None else {}),
                'fieldVerification': convert_numpy(branch.get('field_verification', {'status':'not_measured'})),
                'fieldCorroboration': convert_numpy(branch.get('corroboration', {'status':'not_measured', 'stretches':[]})),
                'mainPoints': points.tolist(),
                'displayOrientation': family,
                'displayDescription': (f"HCP partial placed per rim cell from {model['stations']} measured stations"
                                       if model is not None
                                       else 'HCP partial measured by signed atom-bond closure and displacement winding'
                                       if branch.get('method') == 'reciprocal_bond_circuits'
                                       else 'Measured HCP track with field-corroborated stretches'
                                       if branch.get('corroboration', {}).get('status') == 'supported'
                                       else 'Measured HCP partial candidate'),
                'burgersType': family,
                'burgersVector': vector.tolist(),
                'burgersMagnitude': float(np.linalg.norm(vector)),
                'partialId': branch.get('line_id'),
            })
    return lines


def _hcp_contour_content(loops: List[Dict]) -> Dict:
    """What the statistics count of the exported contours `loops` (one cluster) without the linked drawing, as
    savi_studio.comparisons.savi_line_records and comparison_family do: {family: length}. Used for the c content
    the measured lines are compared with (HD-005)."""
    names = {'<0001>': 'c', '1/3<11-20>': 'a', '1/3<11-23>': 'c+a', '1/6<20-23>': 'c/2+p',
             '1/6<20-23> (numeric c/2+p)': 'c/2+p', '1/2<0001> (numeric partial)': 'c/2',
             '1/3<10-10> (basal partial)': 'p', '1/3<10-10>': 'p'}
    out = {}

    def add(family, length):
        family = 'c/2+p' if family == 'Mixed c/2+p member variants' else str(family).split('-type (')[0]
        out[family] = out.get(family, 0.0) + float(length or 0.0)
    for loop in loops:
        if loop.get('isChild') or loop.get('smallUnread'):
            continue
        if (loop.get('collective') or {}).get('verdict') == 'not collective':
            continue
        if ((loop.get('basalShear') or {}).get('parent') or {}).get('shown') == 'parent':
            continue
        composite = loop.get('composite') or {}
        if loop.get('burgersType') != '||#' and not composite.get('segments'):
            family = loop.get('burgersType') or ''
            if family == 'undetermined' and loop.get('burgersAnnotation'):
                from .hcp_family_evidence import contour_class
                family = contour_class(loop['burgersAnnotation'])['label']
            add(names.get(family, family), loop.get('length'))
            continue
        for segment in composite.get('segments') or []:
            label, name = segment.get('cls') or 'unresolved', segment.get('name') or ''
            if label == 'half' and (name.startswith('Frank 1/6[') or '1/6<20-23>' in name):
                label = 'c/2+p'
            if label == 'unresolved':
                from .hcp_family_evidence import segment_class
                evidence = segment.get('burgers_evidence_class') or segment_class(segment, composite)
                if segment.get('burgers_evidence_class') or evidence['basis'] != 'insufficient_evidence':
                    label = evidence['label']
            add(names.get(label, label), segment.get('length'))
    return out


# How an end that meets no other line is worded (hcp_partial_network, step 10). Each still says "free end".
_HCP_END_TEXT = {'unread atoms': 'free end at atoms the circuits cannot read (a core or a disordered patch)',
                 'mesh edge': 'free end at the edge of the atom window',
                 'vector not followed': 'free end where the closure turns into a vector that is not followed',
                 'junction': 'free end at a junction whose other lines were not followed',
                 'field scan ends': 'free end where the field scan ends',
                 'beside the line it repeats': 'free end beside the line it repeats'}
_HCP_LINE_NAME = {'1/3<10-10>': 'p', '1/3<11-20>': 'a', '<0001>': 'c', '1/3<11-23>': 'c+a'}
_HCP_C_WEIGHT = {'c': 1.0, 'c+a': 1.0, 'c+p': 1.0, 'c/2+p': 0.5, 'c/2': 0.5, '(c+a)/2': 0.5, 'c/2+a': 0.5, 'c/2+2p': 0.5}


def _direct_networks(cascade, base_loops):
    """Report the actual graph, without tracing, snapping, bridges or axis reprojection.

    In direct partial mode only the fitted graph contributes. Contours are
    context even on abstention. Perfect modes retain parent/sheet reporting.
    """
    from .hcp_partial_network import NETWORK_COVER, cascade_partial_networks
    partial = 'hcp_partial_analysis' in cascade
    strict = cascade.get('hcp_perfect_mode') == 'strict'
    loops = [] if partial else (base_loops if base_loops is not None else _extract_loops_base(cascade))
    out = []
    for cid, net in cascade_partial_networks(cascade).items():
        content = _hcp_contour_content([lp for lp in loops if str(lp.get('clusterId')) == cid])
        if strict and content:
            continue
        carried = sum(_HCP_C_WEIGHT.get(_HCP_LINE_NAME.get(k, k), 0) * v for k, v in net['length'].items())
        axial = sum(_HCP_C_WEIGHT.get(k, 0) * v for k, v in content.items())
        basal = net['length'].get('1/3<11-20>', 0)
        use = partial or (carried >= NETWORK_COVER * axial and basal >= NETWORK_COVER * content.get('a', 0)
                          and (carried > 0 or basal > 0))
        counted = {}
        for line in net['lines']:
            family = _HCP_LINE_NAME.get(line['burgers_type'], line['burgers_type'])
            count = use and (partial or family == 'a' or family in _HCP_C_WEIGHT)
            joined = ['closed on itself'] if line['closed'] else [f'fitted junction {i}' for i in line['ends']]
            line.update(counted=count, ends_join=joined,
                        not_counted=None if count else ('contours retained' if not use else 'basal link'))
            if count:
                key = line['burgers_type']
                counted[key] = counted.get(key, 0.) + line['length']
        method = 'ideal-site displacement fit' if net['method'] == 'ideal_site_displacement' else 'direct displacement fit'
        net.update(clusterId=cid, counted_length=counted, replaces_contours=bool(counted),
                   c_content=None if partial else axial, c_carried=carried, parent_rims=[], report_by_closure=False,
                   counts=method if counted else 'contours retained')
        out.append(convert_numpy(net))
    return out


def hcp_partial_networks_for_export(cascade: Dict, base_loops: Optional[List[Dict]] = None) -> List[Dict]:
    """HD-005: per cluster, the linked network of its measured partial lines (hcp_partial_network), with which
    lines the mode counts. Only when the network drawing is on.

    The lines take the place of the contours of their cluster only where they carry the loop: `c_share` is the
    length of the lines with a c component (a line with c/2 counts half; a resolved partial and a fragment not at
    all) over the c content of the loop, and the lines are the report from NETWORK_COVER of it upwards. The c
    content of the loop is the rim length of its c or c+a parent (standing or in pieces); in a cluster without
    such a parent it is the c content of the contours the statistics count there (`_hcp_contour_content`, a
    contour with c/2 counts half). Where the contours hold no c content at all, the lines are the report where
    they hold some, or where no contour is counted. Below the share the contours stay the report as without the
    switch and the lines are drawn as detail."""
    from .hcp_partial_network import (NETWORK_COVER, beside_contour, cascade_partial_networks, contour_beside, counts_basal,
                                      network_drawing, parent_rim, record_box, strict_reports_lines)
    if not network_drawing(cascade):
        return []
    if cascade.get('hcp_direct'):
        return _direct_networks(cascade, base_loops)
    partial_mode = counts_basal(cascade)
    strict = strict_reports_lines(cascade)
    loops = {str(k): v for k, v in (cascade.get('loops') or {}).items()}
    c = float(cascade.get('lat_c') or 0.0)
    out = []
    exported = {}                             # the contours as exported, by cluster (made only where needed)

    def contours_of(cid):
        if not exported:
            exported[None] = []
            for lp in (base_loops if base_loops is not None else _extract_loops_base(cascade)):
                exported.setdefault(str(lp.get('clusterId')), []).append(lp)
        return exported.get(str(cid), [])
    for cid, net in cascade_partial_networks(cascade).items():
        mine = loops.get(str(cid), [])
        parent = next((lp['partial_of'] for lp in mine if lp.get('partial_of')), None)
        pieces = parent is not None
        standing = [lp for lp in mine if _hcp_counted_parent(cascade, cid, lp)]
        parent_length = max([float(lp.get('length') or 0.0) for lp in standing]
                            + [float((parent or {}).get('length') or 0.0)])

        def axial(line):                      # 1 for a line with c, 0.5 with c/2, 0 without
            z = abs(line['burgers_vector'][2])
            return 0.0 if z < 0.2 else 0.5 if c and z < 0.75 * c else 1.0

        def perfect_part(line):               # counted in perfect-dissociated: a c component, or a whole a
            return axial(line) > 0 or line['burgers_type'] == '1/3<11-20>'
        carried = sum(axial(ln) * ln['length'] for ln in net['lines'] + net.get('links', [])
                      if 'resolved_of' not in ln and not ln.get('fragment'))
        if parent_length > 0:
            content, held = parent_length, None
            c_share = float(carried / parent_length)
            replaces = c_share >= NETWORK_COVER
        else:
            # no c or c+a parent: the lines against the c content of the contours the statistics count here
            held = _hcp_contour_content(contours_of(cid))
            content = float(sum(_HCP_C_WEIGHT.get(f, 0.0) * v for f, v in held.items()))
            c_share = float(carried / content) if content > 0 else 0.0
            replaces = c_share >= NETWORK_COVER if content > 0 else bool(carried > 0 or not any(v > 0 for v in held.values()))
        # A network closed by measurement is a complete reading of the lines of its cluster, whatever the contours
        # there add up to: every line ends on a junction, every junction conserves the Burgers vector, and what
        # was joined across gaps or required by two junctions is under 1 - NETWORK_COVER of the length. Where it
        # carries c content it is the report. (Full set: the 3 nm c loop after the transformation and the 2 nm c
        # ellipse have the same closed network in every state, c/2+p and c/2 over 120 A, while their contours
        # vary between 100 and 233 A of c/2+p from state to state.)
        kept = [ln for ln in net['lines'] if 'resolved_of' not in ln and not ln.get('fragment')]
        required = sum(k['length'] for k in net.get('links', []))
        total = sum(ln['length'] for ln in kept) + required
        measured_share = float(1.0 - (sum(ln.get('inferred_length', 0.0) for ln in kept) + required) / total) if total > 0 else 0.0
        closed = bool(kept and carried > 0 and net.get('free_ends', 0) == 0 and measured_share >= NETWORK_COVER
                      and all(float(n.get('residual_A', 0.0)) < 0.2 for n in net['nodes']))
        by_closure = closed and not replaces
        replaces = bool(replaces or closed)
        # Partial mode counts every line. Perfect-dissociated: where the parent loop stands (no pieces) it is the
        # report and the lines are detail; where it is in pieces, or where the cluster has no c or c+a parent, the
        # lines with a c component (and whole a lines) are counted and the basal partials, which bound the faults
        # between them, are drawn as links. A parent stands for the loop only where it is the one contour with c
        # content the statistics count in its cluster: beside other such contours the loop is partly dissociated
        # (full set, 3 nm c at the end of the fixed-box minimisation: a c contour of 70 A beside 188 A of c/2+p
        # contours), and it is reported as partial mode does, the lines with a c component and the parent's own
        # line where none runs along it.
        partly = bool(replaces and standing and not pieces and not partial_mode and any(
            _HCP_C_WEIGHT.get(f, 0.0) > 0 and v > 0 for f, v in _hcp_contour_content(
                [lp for lp in contours_of(cid)
                 if lp.get('loopIndex') not in [s.get('loop_index') for s in standing]]).items()))
        counts_lines = replaces and (partial_mode or pieces or not standing or partly)
        if strict and not counts_lines:
            continue                          # strict perfect: the parent or the contours are the report, as without the lines
        why_not = ('detail of the parent loop, which is counted' if replaces else
                   f"detail: the measured lines carry {100 * c_share:.0f}% of the loop's c content, so its contours stay the report"
                   if parent_length > 0 else
                   f"detail: the measured lines carry {100 * c_share:.0f}% of the c content of the contours here, which stay the report"
                   if content > 0 else 'detail: neither the lines nor the contours here hold c content; the contours stay the report')
        nodes = {n['index']: n for n in net['nodes']}
        for line in net['lines']:
            detail = 'resolved_of' in line          # one of the two partials a c+p line is resolved into
            fragment = bool(line.get('fragment'))   # shorter than three lattice spacings and joined to nothing
            line['counted'] = bool(counts_lines and not detail and not fragment and (partial_mode or perfect_part(line)))
            line['not_counted'] = (None if line['counted'] else
                                   f"one of the two partials of the {_HCP_LINE_NAME.get(net['lines'][line['resolved_of']]['burgers_type'], net['lines'][line['resolved_of']]['burgers_type'])} line beside it, which is counted" if detail else
                                   'fragment shorter than three lattice spacings that joins no line' if fragment else
                                   'line without a c component: bounds the faults of the dissociated loop, drawn as a link'
                                   if counts_lines else why_not)
            line['ends_join'] = [] if detail or fragment else ['closed on itself'] if line.get('closed') else [
                _HCP_END_TEXT.get(why, 'free end') if e is None else
                f"{len(nodes[e]['lines'])} lines meet" + (' across a gap' if nodes[e]['kind'] == 'bridged' else '')
                + (', Burgers vector conserved' if nodes[e]['residual_type'] == '0' else f", an arm {nodes[e]['residual_type']} not measured")
                for e, why in zip(line['ends'], line.get('end_causes') or [None, None])]
        # A whole a line by circuits that runs along the contour of an a loop the statistics count is that loop's
        # rim seen a second time: the loop stays the report, the line is drawn as its detail.
        #
        # Except where the rim is not a all the way round: lines with a c component join the a lines there, and
        # the lines measured along the contour (whole a lines, and p lines, two to a split stretch) make up less
        # than NETWORK_COVER of its length. Then the loop is a only over its measured a lines; they are counted
        # and the contour is the outline. (50 keV cascade, a contour of 97 A with one a line of 37 A that ends on
        # a c/2+p line at both ends: circuits on the atoms at 24 points round the contour read a at 8, a vector
        # with c/2 at 12 and p at 4. On the controls the measured lines make up 0.6 to 1.2 of every such contour.)
        whole_a = [ln for ln in net['lines'] if ln['counted'] and ln['burgers_type'] == '1/3<11-20>']
        a_rims_as_lines, with_a_line = [], []
        if whole_a:
            rims = [lp for lp in contours_of(cid) if lp.get('burgersType') == '1/3<11-20>' and lp.get('points')
                    and _hcp_contour_content([lp])]

            def along(line, lp):
                return beside_contour(line['points'], lp['points'], float(cascade['lat_param']), record_box(cascade))
            beside = {}                           # contour -> the whole a lines that run along it
            for line in whole_a:
                share, k = max([(along(line, lp), -k) for k, lp in enumerate(rims)] or [(0.0, 0)])
                if share >= NETWORK_COVER:
                    beside.setdefault(-k, []).append((line, share))
            for k, found in beside.items():
                lp = rims[k]
                with_a_line.append(lp.get('loopIndex'))
                split = [ln for ln in net['lines'] if ln['burgers_type'] == '1/3<10-10>' and 'resolved_of' not in ln
                         and not ln.get('fragment') and along(ln, lp) >= NETWORK_COVER]
                measured = sum(ln['length'] for ln, _s in found) + 0.5 * sum(ln['length'] for ln in split)
                joins_c = any(axial(net['lines'][j]) > 0 and net['lines'][j]['counted']
                              for ln, _s in found for e in ln['ends'] if e is not None for j in nodes[e]['lines'])
                if joins_c and measured < NETWORK_COVER * float(lp.get('length') or 0.0):
                    a_rims_as_lines.append(lp.get('loopIndex'))
                    for ln, share in found:
                        ln.update(beside_loop=round(share, 2), in_place_of_contour=lp.get('loopIndex'))
                    continue
                for ln, share in found:
                    ln.update(counted=False, beside_loop=round(share, 2),
                              not_counted='the rim of the a loop beside it seen by circuits; the loop is counted')
                # A whole a line joined to such a rim line, each end at a junction of the rim or on the contour, is the rim seen once
                # more (a short stretch where the tracer took a second path between two junctions of the rim).
                # (50 keV cascade, cluster 182: two a lines of 10 A between junctions of a rim traced over 80 A.)
                rim_nodes = {e for ln, _s in found for e in ln['ends'] if e is not None}
                for ln in whole_a:
                    if (ln['counted'] and len(ln['points']) >= 2 and any(e in rim_nodes for e in ln['ends'])
                            and None not in ln['ends']
                            and all(e in rim_nodes or along(dict(points=stub), lp) >= 0.99
                                    for e, stub in zip(ln['ends'], (ln['points'][:2], ln['points'][-2:])))):
                        ln.update(counted=False, beside_loop=round(along(ln, lp), 2),
                                  not_counted='a second path between two junctions of the rim of the a loop beside '
                                              'it; the loop is counted')
        # An a contour of five atoms or fewer with no a line measured along it and counted lines with c content
        # along NETWORK_COVER of it is not a loop of its own: the outline of a few atoms on those lines. (Full
        # set, 2 nm c at 3 ps: a basal contour of 4 atoms read a, 22 A, with c/2 lines along all of it; circuits on
        # the atoms at five points round it read no a.) Owner, 10 December: a contour of five atoms or fewer is
        # dropped only where needed.
        small_a = []
        if counts_lines and (base_loops is not None or any(
                str(lp.get('burgers_type')) == '1/3<11-20>' and 0 < int(lp.get('n_sia') or lp.get('n_vac') or 0) <= 5
                for lp in mine)):
            c_paths = ([ln['points'] for ln in net['lines'] if ln['counted'] and axial(ln) > 0]
                       + [k['points'] for k in net.get('links', []) if axial(k) > 0])
            for lp in contours_of(cid) if c_paths else []:
                if (lp.get('burgersType') == '1/3<11-20>' and lp.get('points') and _hcp_contour_content([lp])
                        and 0 < int(lp.get('nSia') or lp.get('nVac') or 0) <= 5 and lp.get('loopIndex') not in with_a_line
                        and contour_beside(lp['points'], c_paths, float(cascade['lat_param']), record_box(cascade)) >= NETWORK_COVER):
                    small_a.append(lp.get('loopIndex'))
        # A line 1/2<10-10> that joins no line of another family and runs along the contour of an a loop is a
        # stretch of that loop's rim faulted on its prism plane (a = 1/2<10-10> + 1/6<11-20>, the second partial
        # is not measured): the loop's detail, a free end of it on the rim. Full set: five states of the a
        # vacancy loops, edge stretches of 9 to 11 A along c, 0.92 to 1.00 of each within the rim reach of the
        # contour. 50 keV cascade: two such lines that join only each other, 43 A along an a contour; circuits
        # on the atoms read a and 2/3<10-10> there.
        lone_half = [ln for ln in net['lines'] if ln['burgers_type'] == '1/2<10-10>' and not ln.get('closed')
                     and not ln.get('fragment') and 'resolved_of' not in ln
                     and all(e is None or all(net['lines'][j]['burgers_type'] == '1/2<10-10>' for j in nodes[e]['lines'])
                             for e in ln['ends'])]
        if lone_half:
            # only beside an a loop the statistics count: an outline that is not counted (a basal fault outline
            # read a, a contour of too few atoms) is not a prism loop with a rim
            rims = [lp for lp in contours_of(cid) if lp.get('burgersType') == '1/3<11-20>' and lp.get('points')
                    and _hcp_contour_content([lp]) and lp.get('loopIndex') not in small_a]
            for line in lone_half:
                share = max([beside_contour(line['points'], lp['points'], float(cascade['lat_param']), record_box(cascade))
                             for lp in rims] or [0.0])
                if share >= NETWORK_COVER:
                    line.update(counted=False, beside_loop=round(share, 2), on_rim=True,
                                ends_join=['on the rim of the a loop' if e is None else text
                                           for e, text in zip(line['ends'], line['ends_join'])],
                                not_counted='a stretch of the rim of the a loop beside it, faulted on its prism plane '
                                            '(a = 1/2<10-10> + 1/6<11-20>); the loop is counted')
            # Away from such a rim, a field track 1/2<10-10> with both ends free is not a line that can be counted:
            # a line cannot end inside the crystal, no circuit of lattice steps returns this vector (so the tracer
            # can neither confirm it nor join it), and the line that would pair with it is not measured. Full set
            # at the 20 a detour: 9 such tracks of 11 to 18 A in 9 states, along c between the two sheets of a
            # loop of 3 nm or less; where other lines stand, their junctions conserve without it. Drawn as detail.
            for line in lone_half:
                if line['counted'] and line['ends'] == [None, None] and not line.get('bond_circuits'):
                    line.update(counted=False,
                                not_counted='a field track 1/2<10-10> with both ends free: no closed circuit returns '
                                            'this vector and the line that would pair with it is not measured')
        for link in net.get('links', []):
            # a line two nodes require between them (not measured): counted as the lines of its kind are
            link['counted'] = bool(counts_lines and (partial_mode or perfect_part(link)))
            link['not_counted'] = (None if link['counted'] else
                                   'line without a c component: bounds the faults of the dissociated loop, drawn as a link'
                                   if counts_lines else why_not)
        counted = {}
        for line in net['lines'] + net.get('links', []):
            if line['counted']:
                counted[line['burgers_type']] = counted.get(line['burgers_type'], 0.0) + line['length']
        # Partial mode: a loop read c or c+a is its measured partial lines where they run along it, and its own
        # line only where none is measured (hcp_partial_network.parent_rim); never both over one stretch.
        rims = []
        if counts_lines and (partial_mode or partly):
            for lp in standing:
                rim = parent_rim(lp.get('points', []), net, float(cascade['lat_param']), record_box(cascade))
                if rim['covered'] > 0:
                    rims.append(dict(rim, loop_index=lp.get('loop_index'), burgers_type=lp['burgers_type']))
                    if rim['length']:
                        counted[lp['burgers_type']] = counted.get(lp['burgers_type'], 0.0) + rim['length']
        net['parent_rims'] = rims
        out.append(convert_numpy(dict(net, clusterId=str(cid), counted_length=counted, parent_in_pieces=bool(pieces),
                                      replaces_contours=bool(counts_lines), c_share=c_share, parent_length=parent_length,
                                      c_content=content, c_carried=float(carried), closed_by_measurement=closed,
                                      standing_loops=[lp.get('loop_index') for lp in standing],
                                      a_rims_as_lines=a_rims_as_lines, small_a_outlines=small_a, partly_dissociated=partly, **({'strict_no_parent': True} if strict else {}),
                                      measured_share=measured_share, report_by_closure=bool(by_closure and counts_lines),
                                      **({'contours_hold': held} if held is not None else {}),
                                      **({'parent': dict(burgers_type=parent.get('burgers_type'), length=parent.get('length'),
                                                         pieces=parent.get('pieces'))} if pieces and not partial_mode else {}),
                                      counts=(('all measured partial lines' if partial_mode else
                                               ('no parent loop is named here: ' if strict and not partly else '')
                                               + 'lines with a c component; the others drawn as links')
                                              + (': the lines close on one another at every end and every junction conserves '
                                                 f'the Burgers vector (the contours here would add up to {content:.0f} A of c '
                                                 f'content, the lines carry {carried:.0f} A)' if by_closure else '')) if counts_lines else
                                      'none: ' + why_not.replace('detail: ', '').replace('detail of ', ''))))
    return out


def _hcp_counted_parent(cascade: Dict, cid, loop_data: Dict) -> bool:
    """A contour read c or c+a that the statistics count as that loop (savi_studio.comparisons.savi_line_records):
    not a piece, not a member or envelope of a composite, not a small outline, not marked not collective."""
    family = str(loop_data.get('burgers_type') or '')
    if not family.startswith(('1/3<11-23>', '<0001>')) or loop_data.get('partial_of') or loop_data.get('small_unread'):
        return False
    if loop_data.get('hcp_composite_role') or loop_data.get('basal_shear'):
        return False
    try:
        from .hcp_collective import collective_displacement
        collective = loop_data.get('collective') or collective_displacement(cascade, cid, loop_data)
    except Exception:
        collective = None
    return (collective or {}).get('verdict') != 'not collective'


def _hcp_partial_contour(loop: Dict) -> bool:
    """An exported contour whose content is partial dislocations: a piece of a dissociated parent, a basal fault
    outline, a composite, or a contour read as a partial."""
    return bool(loop.get('partialOf') or loop.get('basalShear') or (loop.get('composite') or {}).get('segments')
                or loop.get('burgersType') in ('||#', '1/6<20-23>', '1/3<10-10>'))


def _hcp_network_lines(cascade: Dict) -> List[Dict]:
    """The lines of the linked networks, drawn where they were measured (smoothed); the stretches that bridge
    two free ends are separate, lighter lines. They replace the per-rim-cell placement and the rim stretches."""
    lines = []
    for net in hcp_partial_networks_for_export(cascade):
        for line in net['lines']:
            n = len(line['line_ids']) + len(line['also'])
            common = dict(lineType='free', lineSource='hcp_partial', closed=False, clusterId=net['clusterId'],
                          displayOrientation=line['burgers_type'], burgersType=line['burgers_type'],
                          burgersVector=line['burgers_vector'],
                          burgersMagnitude=float(np.linalg.norm(line['burgers_vector'])), partialId=line['line_ids'][0])
            if cascade.get('hcp_direct'):
                common['closed'] = line['closed']
                lines.append(dict(common, mainPoints=line['points'], length=line['length'],
                                  network=dict(cluster=net['clusterId'], line=line['index'], line_ids=line['line_ids'],
                                               also=[], ends=line['ends'], counted=line['counted'], ends_join=line['ends_join'],
                                               not_counted=line['not_counted'], method=net['method'],
                                               reconstructed_length=line['length'], bond_circuits=False),
                                  displayDescription='Reconstructed from local atomic displacements. '
                                                     + ('Counted.' if line['counted'] else line['not_counted'])))
                continue
            lines.append(dict(common, mainPoints=line['points'], length=line['length'],
                              network=dict(cluster=net['clusterId'], line=line['index'], line_ids=line['line_ids'],
                                           also=line['also'], ends=line['ends'], counted=line['counted'],
                                           ends_join=line['ends_join'], not_counted=line['not_counted'],
                                           **({'parent': net['parent']} if net.get('parent') else {}),
                                           inferred_length=line.get('inferred_length', 0.0),
                                           traced_length=line.get('traced_length', 0.0),
                                           measured_length=line['measured_length'], bond_circuits=line['bond_circuits']),
                              displayDescription=(f"Measured partial line ({n} measured path{'s' if n != 1 else ''}, smoothed"
                                                  + ('' if line['counted'] else '; basal link, not counted in perfect mode') + ')')))
            for seg in line['inferred']:
                lines.append(dict(common, mainPoints=seg, length=float(np.linalg.norm(np.subtract(seg[1], seg[0]))),
                                  network=dict(cluster=net['clusterId'], line=line['index'], bridge=True, counted=False),
                                  displayDescription='Bridge between two measured line ends (not measured, not counted)'))
        for rim in net.get('parent_rims', []):
            for n, stretch in enumerate(rim['stretches']):
                lines.append(dict(lineType='free', lineSource='hcp_partial', closed=False, clusterId=net['clusterId'],
                                  displayOrientation=rim['burgers_type'], burgersType=rim['burgers_type'],
                                  partialId=f"rim-{net['clusterId']}-{rim['loop_index']}-{n}",
                                  mainPoints=stretch['points'], length=stretch['length'],
                                  network=dict(cluster=net['clusterId'], line=-1000 - n, counted=True, rim=True,
                                               loop=rim['loop_index'], covered=rim['covered']),
                                  displayDescription='Rim of the loop where no partial line is measured beside it '
                                                     '(the loop itself there)'))
        for link in net.get('links', []):
            # the line two measured nodes require between them: a line of its family, inferred over its whole length
            lines.append(dict(lineType='free', lineSource='hcp_partial', closed=False, clusterId=net['clusterId'],
                              displayOrientation=link.get('burgers_type', 'other'), burgersType=link.get('burgers_type', 'other'),
                              burgersVector=link['burgers_vector'],
                              burgersMagnitude=float(np.linalg.norm(link['burgers_vector'])),
                              partialId=f"link-{net['clusterId']}-{link['index']}", mainPoints=link['points'],
                              length=link['length'],
                              network=dict(cluster=net['clusterId'], line=-1 - link['index'], counted=link['counted'],
                                           not_counted=link['not_counted'], between_nodes=link['nodes'],
                                           inferred_length=link['length']),
                              displayDescription='Line between two nodes that their Burgers vectors require (not measured)'))
    return lines


def _hcp_partial_rim_models(cascade: Dict) -> Dict:
    """Rim line models of the HCP loops with measured partials, computed once per record."""
    from .hcp_partial_network import network_drawing
    if network_drawing(cascade):
        return {}                 # the measured lines are drawn as their linked network, not placed on rims
    if str(cascade.get('structure', '')).lower() != 'hcp' or not (cascade.get('hcp_partial_analysis') or {}).get('branches'):
        return {}
    from .hcp_partial_rims import loop_partial_rims
    models = loop_partial_rims(cascade)
    loops = {str(k): v for k, v in (cascade.get('loops') or {}).items()}
    for (cid, index), model in models.items():
        model['loop_index'] = loops[cid][index].get('loop_index', index)
    return models


def _hcp_rim_run_lines(cascade: Dict, loops: List[Dict]) -> List[Dict]:
    """The stretches of a loop's rim that stay drawn in the partial view (fewer than two partials placed: no
    partial, or one whose partner was not measured), as lines in the loop's own family. With the placed
    partials, which join them, they replace the plain contour; they are drawn, not counted."""
    by_key = {(str(l.get('clusterId')), l.get('loopIndex')): l for l in loops}
    out = []
    for (cid, index), model in _hcp_partial_rim_models(cascade).items():
        loop = by_key.get((cid, model['loop_index']), {})
        for run in model['rim_runs']:
            out.append(convert_numpy({
                'lineType': 'free', 'lineSource': 'hcp_rim', 'clusterId': cid,
                'loopIndex': model['loop_index'], 'mainPoints': run['points'], 'length': run['length'],
                'arc': run['arc'], 'rimLength': model['rim_length'], 'splitLength': model['split_length'],
                'closed': bool(len(run['points']) > 2 and np.allclose(run['points'][0], run['points'][-1])),
                **{k: loop[k] for k in ('displayOrientation', 'displayFamily', 'displayDescription', 'burgersType',
                                        'burgersVector', 'orient', 'forceAlign') if k in loop},
            }))
    return out


def _hcp_placed_partials(cascade: Dict):
    """(placed, pooled): the placed partial for the first measured line of each one, and the ids of measured
    lines pooled into another partial (same line measured twice, or the same line seen by the field track)."""
    placed, pooled = {}, set()
    for (cid, index), model in _hcp_partial_rim_models(cascade).items():
        for k, partial in enumerate(model['partials']):
            ids = [i for i in partial['line_ids'] if i is not None]
            if not ids:
                continue
            placed[ids[0]] = dict(partial, cluster=cid, loop_list_index=index, partial_index=k,
                                  loopIndex=model['loop_index'],
                                  cell_A=model['cell_A'], version=model['version'])
            pooled.update(ids[1:])
            pooled.update(t['line_id'] for t in partial.get('same_line_field_tracks', []) if t.get('line_id') is not None)
    return placed, pooled


def hcp_partial_rims_for_export(cascade: Dict) -> List[Dict]:
    """Per loop: the rim stretches with placed partials (split spans) and without (compact runs)."""
    out = []
    loops = {str(k): v for k, v in (cascade.get('loops') or {}).items()}
    for (cid, index), model in _hcp_partial_rim_models(cascade).items():
        lp = loops[cid][index]
        out.append(convert_numpy(dict(
            clusterId=cid, loopIndex=lp.get('loop_index', index), burgersType=lp.get('burgers_type'),
            version=model['version'], cellA=model['cell_A'], rimLength=model['rim_length'],
            splitLength=model['split_length'], unplaced=model['unplaced'],
            splitSpans=[dict(arc=x['arc'], points=x['points'], length=x['length'], partials=x['partials'], state=x['state'])
                        for x in model['split_spans']],
            compactRuns=[dict(arc=x['arc'], points=x['points'], length=x['length']) for x in model['compact_runs']],
            rimRuns=[dict(arc=x['arc'], points=x['points'], length=x['length']) for x in model['rim_runs']],
            rimDrawnLength=model['rim_drawn_length'], nodes=model['nodes'],
            partials=[dict(burgersType=x['burgers_type'], length=x['length'], lineIds=x['line_ids'], arc=x['arc'],
                           stations=x['stations'], cells=x['cells'], closed=x['closed'],
                           offsetRadialA=x['offset_radial_A'], offsetNormalA=x['offset_normal_A'], ends=x['ends'])
                      for x in model['partials']])))
    return out


def extract_clusters(cascade: Dict) -> List[Dict]:
    """Extract cluster information."""
    clusters = []
    
    cluster_sizes = cascade.get('cluster_sizes', {})
    cluster_indices = cascade.get('clusters', {})
    cluster_classes = cascade.get('cluster_classes', {}).get('savi', {})
    
    for cid, indices in cluster_indices.items():
        cluster = {
            'id': str(cid),
            'size': int(cluster_sizes.get(cid, len(indices))),
            'defectIndices': [int(i) for i in indices],
        }
        
        if cid in cluster_classes:
            cluster['morphology'] = cluster_classes[cid].get('morph', 'unknown')
        
        clusters.append(cluster)
    
    return clusters


def export_cascade_for_threejs(cascade: Dict, output_path: Optional[str] = None, *, context_significance: bool = False) -> Dict:
    """
    Export cascade dictionary to JSON format for Three.js visualization.

    Args:
        cascade: Cascade dictionary (from pickle or processing)
        output_path: Optional path to save JSON file
        context_significance: Use the explicitly labelled HCP context-confidence
            view; preserve raw significance in rawIsSignificant. Default keeps
            the extraction view. Counts, geometry and membership are retained.

    Returns:
        Dictionary in Three.js visualization format
    """
    # Extract cluster statistics
    defects_list = extract_defects(cascade)
    clusters_list = extract_clusters(cascade)

    # Calculate cluster statistics
    sia_defects = [d for d in defects_list if d['type'] == 'sia']
    vac_defects = [d for d in defects_list if d['type'] == 'vacancy']

    sia_clusters = [c for c in clusters_list if c['size'] > 0]
    vac_clusters = [c for c in clusters_list if c['size'] < 0]

    sia_in_clusters = sum(1 for d in sia_defects if d['clusterLabel'] >= 0)
    vac_in_clusters = sum(1 for d in vac_defects if d['clusterLabel'] >= 0)

    max_sia_cluster = max([c['size'] for c in sia_clusters], default=0)
    max_vac_cluster = abs(min([c['size'] for c in vac_clusters], default=0))

    boundary_defects = sum(1 for d in defects_list if d.get('isBoundary', False))

    substrate = cascade.get('substrate', cascade.get('element', ''))
    
    # Handle dynamic atom type mapping
    atom_type_map = None
    if substrate.lower() == 'nifecr':
        atom_type_map = {1: 'Ni', 2: 'Fe', 3: 'Cr'}
    elif substrate.lower() == 'wtati':
        atom_type_map = {1: 'W', 2: 'Ta', 3: 'Ti'}
    
    xyz_file_raw = cascade.get('xyz_file', '') or ''
    xyz_file_name = Path(str(xyz_file_raw)).name if xyz_file_raw else None

    viz_data = {
        # Metadata
        'id': cascade.get('id'),
        'structure': cascade.get('structure', 'bcc'),
        'boxSize': convert_numpy(cascade.get('box', [100, 100, 100])),
        'latticeConst': float(cascade.get('lat_param', 3.0)),
        'nSia': int(cascade.get('n_sia', 0)),
        'nVac': int(cascade.get('n_vac', 0)),

        # Source file info
        'xyzFile': xyz_file_name,

        # Additional metadata
        'substrate': substrate,
        'potential': cascade.get('potential', cascade.get('pot', '')),
        'energy': float(cascade.get('energy', cascade.get('pkEnergy', 0))),
        'author': cascade.get('author', ''),
        
        # Alloy info
        'atomTypeMap': atom_type_map,

        # Cluster statistics
        'nClustersI': len(sia_clusters),
        'nClustersV': len(vac_clusters),
        'maxClusterSizeI': max_sia_cluster,
        'maxClusterSizeV': max_vac_cluster,
        'inClusterI': sia_in_clusters,
        'inClusterV': vac_in_clusters,
        'boundaryDefects': boundary_defects,

        # Extracted components
        'defects': defects_list,
        'loops': extract_loops(cascade),
        'collectiveFootprints': cascade.get('collective_footprints'),
        **({'hcpCComponents': cascade['hcp_c_components']}
           if cascade.get('structure', '').lower() == 'hcp' and 'hcp_c_components' in cascade else {}),
        **({'hcpRowQualification': cascade['hcp_row_qualification']}
           if cascade.get('structure', '').lower() == 'hcp' and 'hcp_row_qualification' in cascade else {}),
        **({'hcpAssignment': cascade['hcp_assignment']}
           if cascade.get('structure', '').lower() == 'hcp' and 'hcp_assignment' in cascade else {}),
        **({'hcpDisplacementResolution': convert_numpy(cascade['hcp_displacement_resolution'])}
           if cascade.get('structure', '').lower() == 'hcp' and 'hcp_displacement_resolution' in cascade else {}),
        **({'hcpPerfectMode': cascade['hcp_perfect_mode']}
           if cascade.get('structure', '').lower() == 'hcp' and cascade.get('hcp_perfect_mode') in ('strict', 'dissociated')
           else {}),
        **({'hcpLoopAnalysis': convert_numpy(cascade['hcp_loop_analysis'])}
           if 'hcp_loop_analysis' in cascade else {}),
        **({'hcpDirect': cascade['hcp_direct']} if cascade.get('hcp_direct') else {}),
        **({'hcpPartialAnalysis': convert_numpy(cascade['hcp_partial_analysis'])}
           if cascade.get('structure', '').lower() == 'hcp' and 'hcp_partial_analysis' in cascade else {}),
        **({'hcpPartialRims': rims} if (rims := hcp_partial_rims_for_export(cascade)) else {}),
        **({'hcpPartialNetwork': nets} if (nets := hcp_partial_networks_for_export(cascade)) else {}),
        **({'hcpPopulationAudit': cascade['population_audit']}
           if cascade.get('structure', '').lower() == 'hcp' and 'population_audit' in cascade else {}),
        'aggregateEnvelopes': cascade.get('aggregate_envelopes'),
        'lines': extract_lines(cascade),
        'clusters': clusters_list,
    }

    if str(cascade.get('structure', '')).lower() == 'fcc' and 'rim_junctions' in cascade:
        viz_data['rimJunctions'] = convert_numpy(cascade['rim_junctions'])
        if 'rim_fault_content' in cascade:
            viz_data['fccRimFaultContent'] = convert_numpy(cascade['rim_fault_content'])
        viz_data['faultTetrahedra'] = convert_numpy(cascade.get('fault_tetrahedra', []))
        if 'fault_structures' in cascade:
            viz_data['faultStructures'] = convert_numpy(cascade['fault_structures'])
        if 'free_fault_strips' in cascade:
            viz_data['freeFaultStrips'] = convert_numpy(cascade['free_fault_strips'])

    if str(cascade.get('structure', '')).lower() == 'hcp' and cascade.get('hcp_complexes'):
        viz_data['hcpComplexes'] = convert_numpy(cascade['hcp_complexes'])
        if context_significance:
            viz_data['confidenceView'] = 'hcp_context_v1'
            for item in viz_data['defects'] + viz_data['loops']:
                if 'contextIsSignificant' in item:
                    item['rawIsSignificant'] = bool(item.get('isSignificant', False))
                    item['isSignificant'] = bool(item['contextIsSignificant'])
        for cluster in clusters_list:
            summaries = [s for s in viz_data['hcpComplexes'] if s['cluster'] == cluster['id']]
            if summaries:
                cluster['supportSummaries'] = summaries

    # Add HCP-specific fields
    if cascade.get('structure') == 'hcp':
        if 'lat_c' in cascade:
            viz_data['latticeConstC'] = float(cascade['lat_c'])
    
    if str(cascade.get('structure', '')).lower() == 'fcc' and 'fault_jumps' in cascade:
        field = dict(cascade.get('fcc_displacement_field') or {})
        field.update(jumps=cascade['fault_jumps'], cutoff=(cascade.get('fault_stream') or {}).get('t_low'),
                     frank=cascade.get('frank_jump'))
        viz_data['fccDisplacementField'] = convert_numpy(field)

    if output_path:
        with open(output_path, 'w') as f:
            json.dump(viz_data, f, indent=2)
        logger.info(f"Exported to {output_path}")
        logger.info(f"  Defects: {len(viz_data['defects'])}")
        logger.info(f"  Loops: {len(viz_data['loops'])}")
        logger.info(f"  Lines: {len(viz_data['lines'])}")
        logger.info(f"  Clusters: {len(viz_data['clusters'])}")
    
    viz_data['lines'] = viz_data['lines'] + _hcp_rim_run_lines(cascade, viz_data['loops'])
    return viz_data


def export_cascade_to_split_file(cascade: Dict, output_dir: Path, index: int, base_name: str = "cascade") -> Dict:
    """
    Export a single cascade to a split file immediately (streaming).

    Args:
        cascade: Cascade dictionary
        output_dir: Directory to save the file (must already exist)
        index: Global index for this cascade (used in filename)
        base_name: Base name for the file

    Returns:
        Manifest summary item dict (lightweight — no full viz data retained)
    """
    filename = f"{base_name}_{index}.json"
    viz_data = export_cascade_for_threejs(cascade)
    with open(Path(output_dir) / filename, 'w') as f:
        json.dump(viz_data, f)
    return {
        "fileName": filename,
        "index": index,
        "id": viz_data.get("id"),
        "structure": viz_data.get("structure"),
        "energy": viz_data.get("energy"),
        "substrate": viz_data.get("substrate"),
        "potential": viz_data.get("potential"),
        "nSia": viz_data.get("nSia"),
        "nVac": viz_data.get("nVac"),
        "nClustersI": viz_data.get("nClustersI"),
        "nClustersV": viz_data.get("nClustersV"),
        "maxClusterSizeI": viz_data.get("maxClusterSizeI"),
        "maxClusterSizeV": viz_data.get("maxClusterSizeV"),
        "xyzFile": viz_data.get("xyzFile"),
    }


def write_split_manifest(manifest_items: List[Dict], output_dir: Path) -> None:
    """Write (or overwrite) manifest.json for already-exported split files."""
    manifest = {
        "isManifest": True,
        "basePath": "./",
        "items": manifest_items,
    }
    manifest_path = Path(output_dir) / "manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"Wrote manifest ({len(manifest_items)} items) → {manifest_path}")


def export_split_cascades(cascades: List[Dict], output_dir: Path, base_name: str = "cascade") -> None:
    """
    Export list of cascades to split files (manifest + individual files).

    For streaming per-cascade export from process_and_visualize.py use
    export_cascade_to_split_file + write_split_manifest directly instead.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Exporting {len(cascades)} cascades to {output_dir}...")
    manifest_items = []
    for i, cascade in enumerate(cascades):
        item = export_cascade_to_split_file(cascade, output_dir, i, base_name)
        manifest_items.append(item)
    write_split_manifest(manifest_items, output_dir)
    logger.info(f"Exported {len(cascades)} cascades to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Export cascade pickle to JSON for Three.js')
    parser.add_argument('input', help='Input pickle file')
    parser.add_argument('-o', '--output', help='Output JSON file or directory (default: input.json or input_dir)')
    parser.add_argument('--split', action='store_true', help='Split into manifest and individual files (for large datasets)')
    parser.add_argument('--pretty', action='store_true', help='Pretty-print JSON output')
    args = parser.parse_args()
    
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Error: Input file not found: {input_path}")
        return 1
    
    # Load pickle
    logger.info(f"Loading {input_path}...")
    with open(input_path, 'rb') as f:
        data = pickle.load(f)
    
    # Ensure list
    cascades = data if isinstance(data, list) else [data]
    logger.info(f"Loaded {len(cascades)} cascades")

    if args.split:
        # Split mode: Output is a directory
        if args.output:
            output_dir = Path(args.output)
        else:
            output_dir = input_path.parent / (input_path.stem + "_viz")
            
        export_split_cascades(cascades, output_dir, input_path.stem)
        
    else:
        # Single file mode (Array of cascades or single object)
        output_path = Path(args.output) if args.output else input_path.with_suffix('.json')
        
        if len(cascades) == 1:
             # Backward compatibility: Single object if only one
             export_cascade_for_threejs(cascades[0], str(output_path))
        else:
            # Export as array
            viz_list = [export_cascade_for_threejs(c) for c in cascades]
            with open(output_path, 'w') as f:
                indent = 2 if args.pretty else None
                json.dump(viz_list, f, indent=indent)
            logger.info(f"Exported {len(viz_list)} cascades to {output_path}")

    return 0


if __name__ == '__main__':
    exit(main())
