import logging
import numpy as np
from .utils import format_miller_indices, get_direction_family_description, get_hcp_direction_family

logger = logging.getLogger(__name__)

def label_coordinates(cascade):
    """
    Fixed version to correctly label coordinates with SIA information.
    Adds 8 new fields to each coordinate:
    [6] orientation, [7] morphology, [8] component_type, [9] is_boundary,
    [10] component_orientation, [11] is_significant, [12] component_size,
    [13] loop_index  # CHANGED: Now stores sequential loop_index, not samuh_label

    INDEX MAPPING NOTES:
    ====================
    Three data sources with DIFFERENT index conventions:

    1. siavenu (cascade['n_free_sia'][i][0]):
       - Indices are GLOBAL cascade['coords'] indices
       - Generated early, before cluster refinement

    2. venu (cascade['savi'][cid]['venu']['lines'][i]['main']):
       - Indices are GLOBAL cascade['coords'] indices (mapped via getLineFeat→clusterLi)
       - See venuFeat.py:123: [clusterLi[x[1]] for x in line['mainPoints']]
       - Generated after SAVI cluster refinement
       - MORE ACCURATE for refined clusters (use as primary source)

    3. linesData (cascade['lines'][cid]['lines'][i]['mainPoints']):
       - Tuples: (distance, local_idx) where local_idx is index within cascade['clusters'][cid]
       - Must map: global_idx = cascade['clusters'][cid][local_idx]
       - Generated early, before cluster refinement
       - USE ONLY AS FALLBACK when venu doesn't exist

    PRIORITY: venu > siavenu > linesData (venu is most accurate for refined clusters)
    """

    # NEW: Build reverse mapping from coordinate indices to loop indices
    coord_to_loop_index = {}  # Maps global_coord_idx → (cluster_id, loop_index)

    if 'loops' in cascade:
        for cid, loops_list in cascade['loops'].items():
            for loop_data in loops_list:
                loop_idx = loop_data.get('loop_index', -1)
                coord_indices = loop_data.get('coord_indices', [])
                for coord_idx in coord_indices:
                    coord_to_loop_index[coord_idx] = (cid, loop_idx)

    # Initialize all coordinates with default values
    for coord in cascade['coords']:
        if len(coord) == 6:  # Only process if has basic 6 fields
            coord.extend([None, 'point defect', None, coord[5], None, False, 0, -1, None])  # Added coord[14] for ratio
    
    # Fix vacancy clusters right after initialization
    for coord in cascade['coords']:
        if len(coord) >= 14 and coord[3] == 0 and coord[5] == 1 and coord[4] != -1:
            # This is a surviving vacancy in a cluster
            cluster_id = str(coord[4])
            if cluster_id in cascade.get('cluster_sizes', {}):
                cluster_size = cascade['cluster_sizes'][cluster_id]
                if cluster_size < 0:  # Vacancy cluster
                    coord[7] = 'vacancy cluster'
                    coord[12] = abs(cluster_size)

    # Process siavenu data - compute HCP 4-index for all SIA dumbbells
    structure = cascade.get('structure', 'bcc')
    crystal_physics = None
    
    if structure == 'hcp':
        try:
            from .crystal_physics import CrystalPhysics
            lattice_a = cascade.get('lat_param', 3.3)
            lattice_c = cascade.get('lat_c', lattice_a * 1.5545)  # Default c/a ratio for Zr
            crystal_physics = CrystalPhysics(structure, {'a': lattice_a, 'c': lattice_c})
        except Exception as e:
            logger.warning(f"Warning: Could not initialize CrystalPhysics: {e}")
    
    if 'n_free_sia' in cascade:
        for line_data in cascade['n_free_sia']:
            indices, orient = line_data[0], line_data[1]
            
            # Initialize orient_dict
            orient_dict = {}
            
            # Check if orient is a dictionary (from updated venuFeat)
            if isinstance(orient, dict):
                # It is forceAlign dict
                fa = orient
                # Use raw dir for basic fields
                raw_dir = fa.get('dir', (0,0,0))
                orient_dict = {
                    'raw': raw_dir,
                    'rounded': [np.round(raw_dir[0]), np.round(raw_dir[1])] if len(raw_dir) >= 2 else [0,0],
                    'sum': int(np.round(raw_dir[0]) + np.round(raw_dir[1])) + 1 if len(raw_dir) >= 2 else 1
                }
                
                # Copy HCP fields
                if 'type4' in fa: orient_dict['type4'] = fa['type4']
                if 'type4_str' in fa: orient_dict['type4_str'] = fa['type4_str']
                if 'burgers_family' in fa: orient_dict['burgers_family'] = fa['burgers_family']
                if 'family_description' in fa: orient_dict['family_description'] = fa['family_description']
                if 'matched_direction' in fa: orient_dict['matched_direction'] = fa['matched_direction']

            else:
                # Legacy tuple/array
                orient_dict = {
                    'raw': orient,
                    'rounded': [np.round(orient[0]), np.round(orient[1])],
                    'sum': int(np.round(orient[0]) + np.round(orient[1])) + 1  # ADD 1 HERE!
                }
            
                # For HCP, compute dumbbell direction and convert to 4-index (Legacy fallback)
                if structure == 'hcp' and crystal_physics and len(indices) >= 3:
                    try:
                        # Get dumbbell atom positions (indices[1] and indices[2] are the dumbbell atoms)
                        p1 = np.array(cascade['coords'][indices[1]][:3])
                        p2 = np.array(cascade['coords'][indices[2]][:3])
                        
                        # Compute dumbbell direction vector
                        direction = p2 - p1
                        direction_norm = direction / np.linalg.norm(direction)
                        
                        # Use CrystalPhysics to match to standard direction
                        match = crystal_physics.match_direction(direction_norm)
                        if match:
                            orient_dict['type4'] = match.get('indices')
                            orient_dict['type4_str'] = format_miller_indices(match.get('indices'))
                            orient_dict['burgers_family'] = get_hcp_direction_family(match.get('indices'))
                            orient_dict['family_description'] = match.get('family', 'unknown')
                            orient_dict['matched_direction'] = match.get('name', 'unknown')
                    except Exception as e:
                        pass  # Fall back to BCC-style if matching fails
            
            # Apply to all indices in this line
            for idx in indices:
                if 0 <= idx < len(cascade['coords']):
                    cascade['coords'][idx][6] = orient_dict.copy()

    for cid in cascade.get('savi', {}):
        if cid not in cascade['clusters']:
            continue
            
        cluster_indices = cascade['clusters'][cid]
        savi_data = cascade['savi'][cid]
        
        # Get morphology for this cluster
        morphology = 'unknown'
        if 'cluster_classes' in cascade and 'savi' in cascade['cluster_classes']:
            if cid in cascade['cluster_classes']['savi']:
                morphology = cascade['cluster_classes']['savi'][cid].get('morph', 'unknown')

        samuh_dict = {}
        comp_n_sia = savi_data.get('comp_n_sia', {})
        # Process samuh components (rest of the code remains the same)
        if 'samuh' in savi_data and len(savi_data['samuh']) > 1:
            type_names = ["||", "@", "#", "||#", "single", "stray"]
            orient_names = {0: '', 1: '100', 2: '110', 3: '111', 4: '112', 5: '221'}
            # savi_data['samuh'][1] contains the actual component lists
            for type_id, components in enumerate(savi_data['samuh']):
                if type_id >= len(type_names):
                    continue
                    
                type_name = type_names[type_id]
                
                for comp in components:
                    #print(cid, morphology, type_name, len(comp))
                    if len(comp) < 3:
                        continue
                    
                    is_significant = comp[0]
                    comp_label = comp[1] if len(comp) > 1 else None
                    indices = comp[2] if len(comp) > 2 else []
                    
                    # Component size should be true defect count (n_sia), with a
                    # safe fallback to line-count for legacy data.
                    comp_size = comp_n_sia.get(comp_label, comp_n_sia.get(str(comp_label), len(indices)))
                    
                    # Get component orientation and ratio for parallel types
                    comp_orientation = None
                    comp_ratio = None
                    cur_type = str(type_name)
                    if type_id == 0 and len(comp) > 3:  # Parallel component
                        if isinstance(comp[3], dict) and 'verdict' in comp[3]:
                            comp_orientation = orient_names.get(comp[3]['verdict'], '')
                            if comp_orientation: cur_type += '-' + comp_orientation
                        # Extract ratio (Burgers vector components)
                        if isinstance(comp[3], dict) and 'ratio' in comp[3]:
                            comp_ratio = comp[3]['ratio']
                    samuh_dict[comp_label] = {'orient':comp_orientation, 'type': cur_type, 'size': comp_size, 'is_significant':is_significant, 'line_indices': indices, 'ratio': comp_ratio}
                    
        # Now for comp info we can either go to each indices or we can go for each venu and look back at the dict
        # CRITICAL FIX 2: Process venu lines with proper index mapping
        if 'venu' in savi_data:
            venu = savi_data['venu']
            # Process regular lines
            for line in venu.get('lines', []):
                orient = line.get('orient')
                samuh_label = line.get('samuh_label')
                samuh_info = samuh_dict.get(samuh_label, {})
                if orient:
                    orient_dict = {
                        'raw': orient,
                        'rounded': [np.round(orient[0]), np.round(orient[1])],
                        'sum': int(np.round(orient[0]) + np.round(orient[1])) + 1  # ADD 1!
                    }
                    
                    # Copy HCP-specific fields from forceAlign if available
                    force_align = line.get('forceAlign', {})
                    if force_align:
                        if 'type4' in force_align:
                            orient_dict['type4'] = force_align['type4']
                        if 'type4_str' in force_align:
                            orient_dict['type4_str'] = force_align['type4_str']
                        if 'burgers_family' in force_align:
                            orient_dict['burgers_family'] = force_align['burgers_family']
                        if 'family_description' in force_align:
                            orient_dict['family_description'] = force_align['family_description']
                        if 'matched_direction' in force_align:
                            orient_dict['matched_direction'] = force_align['matched_direction']
                    
                    # CRITICAL FIX 3: Map local indices to global indices
                    # NOTE: venu line indices are ALREADY GLOBAL (mapped via getLineFeat→clusterLi)
                    # See venuFeat.py:123: di['lines'].append({'main': [clusterLi[x[1]] for x in line['mainPoints']]})
                    for global_idx in line.get('main', []):
                        if 0 <= global_idx < len(cascade['coords']):
                            cascade['coords'][global_idx][6] = orient_dict
                            cascade['coords'][global_idx][7] = morphology  # morphology
                            cascade['coords'][global_idx][8] = samuh_info.get('type', None)
                            cascade['coords'][global_idx][10] = samuh_info.get('orient', None)  # component_orientation
                            cascade['coords'][global_idx][11] = samuh_info.get('is_significant', None)    # is_significant
                            cascade['coords'][global_idx][12] = samuh_info.get('size', 0)        # component_size
                            # Use the reverse mapping to get loop_index
                            if global_idx in coord_to_loop_index:
                                _, loop_idx = coord_to_loop_index[global_idx]
                                cascade['coords'][global_idx][13] = loop_idx
                            else:
                                cascade['coords'][global_idx][13] = -1  # Not in any loop
                            cascade['coords'][global_idx][14] = samuh_info.get('ratio', None)  # Burgers vector ratio
                    for global_idx in line.get('sub', []):
                        if 0 <= global_idx < len(cascade['coords']):
                            cascade['coords'][global_idx][6] = orient_dict
                            cascade['coords'][global_idx][7] = morphology  # morphology
                            cascade['coords'][global_idx][8] = samuh_info.get('type', None)
                            cascade['coords'][global_idx][10] = samuh_info.get('orient', None)  # component_orientation
                            cascade['coords'][global_idx][11] = samuh_info.get('is_significant', None)    # is_significant
                            cascade['coords'][global_idx][12] = samuh_info.get('size', 0)        # component_size
                            # Use the reverse mapping to get loop_index
                            if global_idx in coord_to_loop_index:
                                _, loop_idx = coord_to_loop_index[global_idx]
                                cascade['coords'][global_idx][13] = loop_idx
                            else:
                                cascade['coords'][global_idx][13] = -1  # Not in any loop
                            cascade['coords'][global_idx][14] = samuh_info.get('ratio', None)  # Burgers vector ratio
            
            # Process threshold lines.
            # NOTE: samuhLinesT can be empty even when linesT is populated.
            # Do not zip three arrays here, otherwise linesT silently gets skipped.
            lines_t = venu.get('linesT', [])
            c_lines_t = venu.get('cLinesT', [])
            samuh_lines_t = venu.get('samuhLinesT', [])
            if lines_t and (len(samuh_lines_t) != len(lines_t)):
                logger.warning(
                    "cid=%s: linesT=%d but samuhLinesT=%d (cLinesT=%d). "
                    "Applying threshold-line orientations with default component labels where missing.",
                    cid, len(lines_t), len(samuh_lines_t), len(c_lines_t)
                )

            for i, line in enumerate(lines_t):
                if i >= len(samuh_lines_t):
                    break  # No samuh data for remaining threshold lines; skip
                orient = line.get('orient')
                samuh_label = samuh_lines_t[i]
                samuh_info = samuh_dict.get(samuh_label, {})
                if orient:
                    orient_dict = {
                        'raw': orient,
                        'rounded': [np.round(orient[0]), np.round(orient[1])],
                        'sum': int(np.round(orient[0]) + np.round(orient[1])) + 1  # ADD 1!
                    }

                    for global_idx in line.get('main', []):
                        if 0 <= global_idx < len(cascade['coords']):
                            cascade['coords'][global_idx][6] = orient_dict
                            cascade['coords'][global_idx][7] = morphology  # morphology
                            cascade['coords'][global_idx][8] = samuh_info.get('type', None)
                            cascade['coords'][global_idx][10] = samuh_info.get('orient', None)  # component_orientation
                            cascade['coords'][global_idx][11] = samuh_info.get('is_significant', None)    # is_significant
                            cascade['coords'][global_idx][12] = samuh_info.get('size', 0)        # component_size
                            # Use the reverse mapping to get loop_index
                            if global_idx in coord_to_loop_index:
                                _, loop_idx = coord_to_loop_index[global_idx]
                                cascade['coords'][global_idx][13] = loop_idx
                            else:
                                cascade['coords'][global_idx][13] = -1  # Not in any loop
                            cascade['coords'][global_idx][14] = samuh_info.get('ratio', None)  # Burgers vector ratio

            for global_idx in venu.get('pointsV', []):
                if 0 <= global_idx < len(cascade['coords']):
                    cascade['coords'][global_idx][6] = {}
                    cascade['coords'][global_idx][7] = morphology  # morphology
                    cascade['coords'][global_idx][8] = None
                    cascade['coords'][global_idx][10] = None  # component_orientation
                    cascade['coords'][global_idx][11] = None    # is_significant
                    cascade['coords'][global_idx][12] = 0        # component_size  
                    cascade['coords'][global_idx][13] = -1       # loop_id

            for global_idx in venu.get('pointsI', []):
                if 0 <= global_idx < len(cascade['coords']):
                    cascade['coords'][global_idx][6] = {}
                    cascade['coords'][global_idx][7] = morphology  # morphology
                    cascade['coords'][global_idx][8] = None
                    cascade['coords'][global_idx][10] = None  # component_orientation
                    cascade['coords'][global_idx][11] = None    # is_significant
                    cascade['coords'][global_idx][12] = 0        # component_size  
                    cascade['coords'][global_idx][13] = -1       # loop_id
                    
        if 'bulk_points' in cascade:
            if cid in cascade['bulk_points']:
                # bulkPoints[cid] is a list of lists (one per component)
                for component_bulk_points in cascade['bulk_points'][cid]:
                    for bulk_idx in component_bulk_points:
                        if bulk_idx < len(cascade['coords']):
                            cascade['coords'][bulk_idx][9] = False  # Not a boundary point
        # Mark boundary points
        """
        if 'border_points' in cascade:
            if cid in cascade['border_points']:
                for boundary_idx in cascade['border_points'][cid]:
                    if boundary_idx < len(cascade['coords']):
                        cascade['coords'][boundary_idx][9] = True
        """

    # NEW: Process expr['linesData'] for HCP-specific orientation data
    # This is the primary source when savi venu data is not available
    # NOTE: linesData mainPoints use LOCAL cluster indices (not global)
    # Must map: global_idx = cascade['clusters'][cid][local_idx]
    if 'lines' in cascade:
        structure = cascade.get('structure', 'bcc')
        lines_data = cascade['lines']

        for cid, cluster_lines_data in lines_data.items():
            # Get cluster's coordinate list for index mapping
            if cid not in cascade['clusters']:
                continue
            cluster_coords = cascade['clusters'][cid]
            if not isinstance(cluster_lines_data, dict):
                continue
                
            # Process 'lines' (main dislocation lines)
            for line in cluster_lines_data.get('lines', []):
                force_align = line.get('forceAlign', {})
                if not force_align:
                    continue
                    
                # Build orient_dict with HCP-specific fields
                orient_dict = {}
                if 'type4_str' in force_align:
                    orient_dict['type4_str'] = force_align['type4_str']
                if 'type4' in force_align:
                    orient_dict['type4'] = force_align['type4']
                if 'burgers_family' in force_align:
                    orient_dict['burgers_family'] = force_align['burgers_family']
                if 'family_description' in force_align:
                    orient_dict['family_description'] = force_align['family_description']
                if 'matched_direction' in force_align:
                    orient_dict['matched_direction'] = force_align['matched_direction']
                if 'type1' in force_align:
                    orient_dict['type1'] = force_align['type1']
                    # Add sum for BCC compatibility
                    if isinstance(force_align['type1'], (tuple, list)):
                        orient_dict['sum'] = sum(force_align['type1'])
                
                # Apply to all point indices in this line
                # NOTE: linesData mainPoints are stored as (distance, local_idx) tuples
                # where local_idx is the index within cluster_coords, NOT global
                # Must map: global_idx = cluster_coords[local_idx]
                for point_info in line.get('mainPoints', []):
                    if isinstance(point_info, tuple):
                        _, local_idx = point_info  # local index within cluster
                    else:
                        local_idx = point_info  # local index within cluster

                    if 0 <= local_idx < len(cluster_coords):
                        idx = cluster_coords[local_idx]  # Map to global index
                        existing = cascade['coords'][idx][6]
                        # CRITICAL FIX: Only apply linesData if venu hasn't already processed this coord
                        # Check for 'raw' or 'sum' which indicates venu has set orientation
                        if existing and isinstance(existing, dict) and ('raw' in existing or 'sum' in existing):
                            # Venu data exists - only supplement with missing HCP-specific fields
                            # Do NOT overwrite core orientation fields (sum, raw, burgers_family, etc.)
                            if structure == 'hcp':
                                if 'type4' not in existing and 'type4' in orient_dict:
                                    existing['type4'] = orient_dict['type4']
                                if 'type4_str' not in existing and 'type4_str' in orient_dict:
                                    existing['type4_str'] = orient_dict['type4_str']
                        else:
                            # No venu data - use linesData as fallback
                            if existing and isinstance(existing, dict):
                                existing.update(orient_dict)
                            else:
                                cascade['coords'][idx][6] = orient_dict.copy()

                # Also process sub-line points
                sub_line = line.get('subLine', {})
                if sub_line:
                    for point_info in sub_line.get('points', []):
                        if isinstance(point_info, tuple):
                            _, local_idx = point_info
                        else:
                            local_idx = point_info

                        if 0 <= local_idx < len(cluster_coords):
                            idx = cluster_coords[local_idx]
                            existing = cascade['coords'][idx][6]
                            # CRITICAL FIX: Same logic as above
                            if existing and isinstance(existing, dict) and ('raw' in existing or 'sum' in existing):
                                # Venu data exists - only supplement HCP fields
                                if structure == 'hcp':
                                    if 'type4' not in existing and 'type4' in orient_dict:
                                        existing['type4'] = orient_dict['type4']
                                    if 'type4_str' not in existing and 'type4_str' in orient_dict:
                                        existing['type4_str'] = orient_dict['type4_str']
                            else:
                                # No venu data - use linesData
                                if existing and isinstance(existing, dict):
                                    existing.update(orient_dict)
                                else:
                                    cascade['coords'][idx][6] = orient_dict.copy()
    
    # Assign orientation to unoriented SIAs in SIA clusters by checking
    # collinearity with existing SAVI lines.  Only assign if the atom
    # lies on (or very close to) an existing line; otherwise leave free.
    n_collinear = 0
    lat = cascade.get('lat_param', 3.0)
    collinear_tol = lat * 0.5  # point-to-line distance tolerance
    for cid in cascade.get('savi', {}):
        sz = cascade.get('cluster_sizes', {}).get(cid, 0)
        if sz <= 0:
            continue
        cl = cascade['clusters'].get(cid, [])
        venu = cascade['savi'][cid].get('venu', {})
        all_lines = list(venu.get('lines', [])) + list(venu.get('linesT', []))
        if not all_lines:
            continue
        # Collect unoriented SIA global indices
        unoriented = []
        for gi in cl:
            c = cascade['coords'][gi]
            if c[3] != 1:
                continue
            o = c[6]
            if o is None or o == 0 or (isinstance(o, dict) and not o):
                unoriented.append(gi)
        if not unoriented:
            continue
        # Build line info: reference point, direction, orient dict, metadata
        line_info = []
        for ln in all_lines:
            fa = ln.get('forceAlign')
            if not fa or not fa.get('eq'):
                continue
            eq = fa['eq']
            r = np.array(eq.r, dtype=float)
            t = np.array(eq.t, dtype=float)
            t_norm = np.linalg.norm(t)
            if t_norm < 1e-12:
                continue
            t = t / t_norm
            orient = ln.get('orient')
            line_info.append((r, t, orient, ln))
        if not line_info:
            continue
        for gi in unoriented:
            pos = np.array(cascade['coords'][gi][:3], dtype=float)
            best_dist = float('inf')
            best_line = None
            for r, t, orient, ln in line_info:
                d = pos - r
                proj = np.dot(d, t)
                perp = d - proj * t
                dist = np.linalg.norm(perp)
                if dist < best_dist:
                    best_dist = dist
                    best_line = ln
            if best_dist <= collinear_tol and best_line is not None:
                orient = best_line.get('orient')
                if orient:
                    orient_dict = {
                        'raw': orient,
                        'rounded': [np.round(orient[0]), np.round(orient[1])],
                        'sum': int(np.round(orient[0]) + np.round(orient[1])) + 1,
                    }
                    cascade['coords'][gi][6] = orient_dict
                    # Copy morphology and component info from the line's members
                    donor_gis = best_line.get('main', [])
                    if donor_gis:
                        donor = donor_gis[0]
                        for field in (7, 8, 10, 11, 12, 13, 14):
                            if field < len(cascade['coords'][donor]):
                                cascade['coords'][gi][field] = cascade['coords'][donor][field]
                    n_collinear += 1
    if n_collinear:
        logger.info(
            "Collinear orientation assigned to %d unoriented SIAs.",
            n_collinear,
        )

    return cascade

# Backward-compatible alias
label_cascade_coordinates = label_coordinates


def get_orientation_string(orient_dict, structure='bcc'):
    """Convert orientation dictionary to string format.
    
    For BCC/FCC: Returns '100', '110', '111'
    For HCP: Returns 4-index like '[2 -1 -1 3]' or family like '<c+a>'
    """
    if not orient_dict:
        return None
    
    # HCP: Check for type4 data
    if structure == 'hcp':
        type4 = orient_dict.get('type4')
        if type4:
            return format_miller_indices(type4, 'hcp')
        family_desc = orient_dict.get('family_description')
        if family_desc:
            return family_desc
    
    # BCC/FCC fallback
    orient_map = {1: '100', 2: '110', 3: '111', 4: '112', 5: '221'}
    orient_sum = orient_dict.get('sum', 0)
    return orient_map.get(orient_sum, str(orient_sum))

def print_cascade_statistics(cascade):
    """Print comprehensive statistics about the cascade."""
    logger.info("=== Cascade Statistics ===\n")
    
    # Basic counts
    total_coords = len(cascade['coords'])
    sia_coords = sum(1 for c in cascade['coords'] if len(c) > 3 and c[3] == 1 and c[5] == 1)
    vac_coords = sum(1 for c in cascade['coords'] if len(c) > 3 and c[3] == 0 and c[5] == 1)
    surviving = sum(1 for c in cascade['coords'] if len(c) > 5 and c[5] == 1)
    
    logger.info(f"Total coordinates: {total_coords}")
    logger.info(f"SIA defects: {sia_coords}")
    logger.info(f"Vacancy defects: {vac_coords}")
    logger.info(f"Surviving defects: {surviving}")
    
    # Cluster statistics
    logger.info(f"\nNumber of clusters: {len(cascade.get('clusters', {}))}")
    cluster_sizes = cascade.get('cluster_sizes', {})
    if cluster_sizes:
        sizes = list(cluster_sizes.values())
        logger.info(f"Cluster sizes: min={min(sizes)}, max={max(sizes)}, mean={np.mean(sizes):.1f}")
    
    # For labeled coordinates only
    if any(len(c) >= 13 for c in cascade['coords']):
        logger.info("\n=== Labeled SIA Statistics ===")
        
        # Morphology distribution
        morphologies = {}
        component_types = {}
        orientations = {}
        component_orientations = {}
        boundary_count = 0
        significant_count = 0
        
        for coord in cascade['coords']:
            if len(coord) >= 13 and coord[3] == 1 and coord[5] == 1:  # SIA and surviving
                # Morphology
                morph = coord[7]
                morphologies[morph] = morphologies.get(morph, 0) + 1
                
                # Component type
                comp_type = coord[8]
                if comp_type:
                    component_types[comp_type] = component_types.get(comp_type, 0) + 1
                
                # Line orientation
                if coord[6]:
                    orient_str = get_orientation_string(coord[6])
                    if orient_str:
                        orientations[orient_str] = orientations.get(orient_str, 0) + 1
                
                # Component orientation
                if coord[10]:
                    component_orientations[coord[10]] = component_orientations.get(coord[10], 0) + 1
                
                # Boundary and significance
                if coord[9]:  # is_boundary
                    boundary_count += 1
                if coord[11]:  # is_significant
                    significant_count += 1
        
        logger.info(f"\nMorphology distribution:")
        for morph, count in sorted(morphologies.items(), key=lambda x: -x[1]):
            logger.info(f"  {morph}: {count} ({100*count/sia_coords:.1f}%)")
        
        logger.info(f"\nComponent type distribution:")
        for comp_type, count in sorted(component_types.items(), key=lambda x: -x[1]):
            logger.info(f"  {comp_type}: {count} ({100*count/sia_coords:.1f}%)")
        
        logger.info(f"\nLine orientation distribution:")
        for orient, count in sorted(orientations.items(), key=lambda x: -x[1]):
            logger.info(f"  {orient}: {count} ({100*count/sia_coords:.1f}%)")
        
        logger.info(f"\nComponent orientation distribution:")
        for orient, count in sorted(component_orientations.items(), key=lambda x: -x[1]):
            logger.info(f"  {orient}: {count} ({100*count/sia_coords:.1f}%)")
        
        logger.info(f"\nBoundary SIAs: {boundary_count} ({100*boundary_count/sia_coords:.1f}%)")
        logger.info(f"SIAs in significant components: {significant_count} ({100*significant_count/sia_coords:.1f}%)")
        
        # Component size statistics
        comp_sizes = [c[12] for c in cascade['coords'] if len(c) >= 13 and c[3] == 1 and c[5] == 1 and c[12] > 0]
        if comp_sizes:
            logger.info(f"\nComponent sizes: min={min(comp_sizes)}, max={max(comp_sizes)}, mean={np.mean(comp_sizes):.1f}")

def cascade_summary_line(cascade):
    """Return a compact one-line summary of cascade processing results.

    Combines info from multiple stages: basic counts, subcascades (ML),
    cluster count, loop stats (SAVI).
    """
    parts = [f"SIA={cascade.get('n_sia','?')}"]

    n_sub = cascade.get('nSub')
    if n_sub is not None:
        parts.append(f"subC={int(n_sub)}")

    n_clust_sia = cascade.get('nclusters_sia')
    max_clust = cascade.get('max_sia_size')
    if n_clust_sia is not None:
        clust_str = f"clustI={n_clust_sia}"
        if max_clust is not None:
            clust_str += f"(max={max_clust})"
        parts.append(clust_str)

    ls = cascade.get('loop_stats')
    if ls:
        n_loops = ls.get('significant_loops', 0)
        tot_len = ls.get('significant_length', 0.0)
        max_len = ls.get('max_length', 0.0)
        by_type = ls.get('by_type', {})
        n_loops_i = by_type.get('interstitial', {}).get('significant_loops', n_loops)
        n_loops_v = by_type.get('vacancy', {}).get('significant_loops', 0)
        if n_loops > 0:
            parts.append(f"loops={n_loops}(I={n_loops_i},V={n_loops_v}) len={tot_len:.1f}Å max={max_len:.1f}Å")
        else:
            parts.append("loops=0")

    n_red = cascade.get('n_reduction', 0)
    if n_red:
        parts.append(f"red={n_red}")

    return " | ".join(parts)


def print_sample_sias(cascade, n=5):
    """Print detailed info for first n SIA defects."""
    logger.info(f"\n=== Sample SIA Defects (first {n}) ===")
    
    count = 0
    for idx, coord in enumerate(cascade['coords']):
        if len(coord) >= 13 and coord[3] == 1 and coord[5] == 1:
            logger.info(f"\nSIA at index {idx}:")
            logger.info(f"  Position: ({coord[0]:.4f}, {coord[1]:.4f}, {coord[2]:.4f})")
            logger.info(f"  Cluster: {coord[4]}")
            
            # Format orientation
            orient_str = get_orientation_string(coord[6]) if coord[6] else "None"
            logger.info(f"  Orientation-line: {orient_str}")
            
            logger.info(f"  Morphology: {coord[7]}")
            logger.info(f"  Component type: {coord[8]}")
            logger.info(f"  Is boundary: {coord[9]}")
            logger.info(f"  Orientation-component: {coord[10]}")
            logger.info(f"  IsComponentSignificant: {coord[11]}")
            logger.info(f"  Component size: {coord[12]}")
            
            count += 1
            if count >= n:
                break

def print_labeled_sia_defects(cascade, limit=10):
    """Print information about labeled SIA defects."""
    logger.info("Labeled SIA Defects:")
    logger.info("-" * 80)
    
    count = 0
    for idx, coord in enumerate(cascade['coords']):
        if len(coord) >= 13 and coord[3] == 1 and coord[5] == 1:  # SIA and surviving
            logger.info(f"\nCoordinate {idx}:")
            logger.info(f"  Position: ({coord[0]:.4f}, {coord[1]:.4f}, {coord[2]:.4f})")
            logger.info(f"  Cluster: {coord[4]}")
            logger.info(f"  Orientation: {coord[6]}")
            logger.info(f"  Morphology: {coord[7]}")
            logger.info(f"  Component Type: {coord[8]}")
            logger.info(f"  Is Boundary: {coord[9]}")
            logger.info(f"  Component Orientation: {coord[10]}")
            logger.info(f"  Is Significant: {coord[11]}")
            logger.info(f"  Component Size: {coord[12]}")
            
            count += 1
            if count >= limit:
                logger.info(f"\n... and {sum(1 for c in cascade['coords'][idx+1:] if len(c) >= 13 and c[3] == 1 and c[5] == 1)} more SIA defects")
                break


# Function to extract all SIA defects with their labels as a structured dataset
def extract_sia_dataset(cascade):
    """Extract all SIA defects with their labels as a structured dataset."""
    sia_data = []
    
    for idx, coord in enumerate(cascade['coords']):
        if len(coord) >= 13 and coord[3] == 1:  # SIA defect
            sia_entry = {
                'index': idx,
                'x': coord[0],
                'y': coord[1], 
                'z': coord[2],
                'cluster_label': coord[4],
                'is_surviving': coord[5] == 1,
                'orientation': coord[6],
                'morphology': coord[7],
                'component_type': coord[8],
                'is_boundary': coord[9],
                'component_orientation': coord[10],
                'is_significant': coord[11],
                'component_size': coord[12]
            }
            sia_data.append(sia_entry)
    
    return sia_data
