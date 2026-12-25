import logging
import numpy as np
from scipy.spatial import distance_matrix
from sklearn.decomposition import PCA
import math
from .config import orientName

logger = logging.getLogger(__name__)

def _hcp_c_over_a(cascade):
    """c/a of an HCP record (lat_c, or lattice_params); None for other structures or when not recorded."""
    if str(cascade.get('structure', '')).lower() != 'hcp':
        return None
    a = cascade.get('lat_param') or (cascade.get('lattice_params') or {}).get('a')
    c = cascade.get('lat_c') or (cascade.get('lattice_params') or {}).get('c')
    return float(c) / float(a) if a and c else None


def calculate_habit_plane(loop_lines, cascade, cid, filter_small_lines=False, 
                         filter_outliers=True, debug=False, return_points=False,
                         length_weight_strength=0.2, survivor_points=None, survivor_weight=0.0):
    """
    Calculate the habit plane for a dislocation loop using least-squares fitting.
    
    Args:
        loop_lines: List of lines forming the loop boundary
        cascade: Cascade data
        cid: Cluster ID
        filter_small_lines: Whether to ignore very small lines
        filter_outliers: Whether to filter lines with angles very different from average
        survivor_points: positions of the loop's surviving interstitials (same frame as the cluster's
            coordinates); with survivor_weight > 0 each joins the fit with that weight, beside the one
            lattice-site centroid per boundary line (weight 0.5 to 1.5). None or 0: sites only.
        
    Returns:
        dict: Contains plane normal, crystallographic indices, confidence, and statistics
    """
    # Gather a single representative centroid per line (dumbbell/crowdion)
    centroids = []
    centroid_weights = []  # Mild inverse-length weights per line
    line_lengths = []
    line_directions = []
    
    if debug:
        logger.debug(f"      [DEBUG] Processing {len(loop_lines)} lines for habit plane calculation")
        logger.debug(f"      [DEBUG] Input line analysis:")
    
    # Note: line length is computed from coordinates (not indices)
    for line_idx, line in enumerate(loop_lines):
        if debug:
            logger.debug(f"      [DEBUG] Entering line iteration {line_idx}")
            if hasattr(line, 'keys'):
                logger.info(f"        Line keys: {list(line.keys())}")
            else:
                logger.info(f"        Line is not a dict/object with keys")
                logger.info(f"        Line content: {line}")
        # Skip if line has deletion flag
        if 'del' in line:
            if debug:
                logger.info(f"        Line {line_idx}: SKIPPED (deletion flag)")
            continue
            
        if 'forceAlign' in line:
            logger.info(f"          ForceAlign keys: {list(line['forceAlign'].keys())}")
        if 'points' in line:
            logger.info(f"          points : {len(line['points'])} points")
        if 'mainPoints' in line:
            logger.info(f"          mainPoints : {len(line['mainPoints'])} points")
            
        # Collect point indices from either 'points' or fallback 'mainPoints'
        main_points = []
        src_key = None
        if 'points' in line and isinstance(line['points'], (list, tuple)):
            src_key = 'points'
            pts_iter = line['points']
        elif 'mainPoints' in line and isinstance(line['mainPoints'], (list, tuple)):
            src_key = 'mainPoints'
            pts_iter = line['mainPoints']
        else:
            pts_iter = []
        for point_info in pts_iter:
            if isinstance(point_info, tuple):
                idx = point_info[1]
            else:
                idx = point_info
            gidx = cascade['clusters'][cid][idx]
            if cascade['coords'][gidx][3] == 1:
                continue
            main_points.append(idx)

        if debug:
            if src_key is not None:
                logger.info(f"          Main points: {len(main_points)} from '{src_key}' key")
            else:
                logger.info(f"          No 'points' or 'mainPoints' key found in line {line_idx}")
        # Get sub-line points if they exist (merge into main_points to preserve current behavior)
        sub_points_added = 0
        if line.get('subLine') and 'points' in line['subLine']:
            for point_info in line['subLine']['points']:
                if isinstance(point_info, tuple):
                    idx = point_info[1] # take idxs
                else:
                    idx = point_info
                if idx in main_points: continue
                gidx = cascade['clusters'][cid][idx]
                if cascade['coords'][gidx][3] == 1: continue
                main_points.append(idx)
                sub_points_added += 1
                #coord = cascade['coords'][cascade['clusters'][cid][idx]][:3]
                
        if debug and sub_points_added > 0:
            logger.info(f"          Sub-line points: {sub_points_added} additional points added")
        
        # Include parent and child points for full crowdion
        if 'children' in line:
            for child_info in line['children']['lines']:
                # Recursively get child points (simplified for now)
                pass #TODO: Implement child point extraction 
        
        # Calculate centroid
        if len(main_points) >= 1:
            coords_mp = [cascade['coords'][cascade['clusters'][cid][idx]][:3] for idx in main_points]
            coords_mp = np.array(coords_mp)
            line_length = len(main_points)

            if debug:
                logger.info(f"          Total points in line: {len(main_points)}")
                logger.info(f"          Line length: {line_length} Å")
                logger.info(f"          Point coordinates:")
                for i, coord in enumerate(coords_mp):
                    logger.info(f"            Point {i}: ({coord[0]:.2f}, {coord[1]:.2f}, {coord[2]:.2f})")

            # Filter small lines if requested
            if filter_small_lines and sub_points_added == 0 and len(pts_iter) < 3:
                if debug:
                    logger.info(f"          Line {line_idx}: SKIPPED (too short)")
                continue

            # Compute centroid for this line and defer weighting until we know median length
            centroid = np.mean(coords_mp, axis=0)
            centroids.append(centroid)
            line_lengths.append(line_length)

            if debug:
                logger.info(f"          Line {line_idx}: ACCEPTED - centroid at ({centroid[0]:.2f}, {centroid[1]:.2f}, {centroid[2]:.2f})")

            # Store line direction for outlier filtering (unused stub)
            if 'forceAlign' in line and 'eq' in line['forceAlign']:
                line_directions.append(line['forceAlign']['eq'].t)
                if debug:
                    direction = line['forceAlign']['eq'].t
                    logger.info(f"          Line direction: ({direction[0]:.3f}, {direction[1]:.3f}, {direction[2]:.3f})")
        else:
            if debug:
                logger.info(f"          Line {line_idx}: SKIPPED (insufficient points: {len(main_points)} < 2)")
    
    if len(centroids) < 3:
        if debug:
            logger.debug(f"      [DEBUG] FAILED: Insufficient centroids for plane fitting ({len(centroids)} < 3)")
        return None
        
    # Convert to numpy arrays
    points = np.array(centroids)

    # Build mild inverse-length weights per line
    lengths = np.array(line_lengths, dtype=float)
    med_len = np.median(lengths) if len(lengths) > 0 else 1.0
    # weight = 1 + s * (median - L) / median, clipped to a gentle range
    raw_weights = 1.0 + float(length_weight_strength) * (med_len - lengths) / (med_len + 1e-6)
    weights = np.clip(raw_weights, 0.5, 1.5)
    centroid_weights = weights
    n_survivors = 0
    if survivor_points is not None and survivor_weight > 0:
        extra = np.asarray(survivor_points, dtype=float).reshape(-1, 3)
        if len(extra):
            n_survivors = len(extra)
            points = np.vstack([points, extra])
            centroid_weights = np.concatenate([centroid_weights, np.full(len(extra), float(survivor_weight))])
    
    if debug:
        logger.debug(f"      [DEBUG] Final centroid cloud summary:")
        logger.info(f"        Total centroids: {len(points)}")
        logger.info(f"        Bounds:")
        logger.info(f"          X: [{np.min(points[:, 0]):.2f}, {np.max(points[:, 0]):.2f}]")
        logger.info(f"          Y: [{np.min(points[:, 1]):.2f}, {np.max(points[:, 1]):.2f}]")
        logger.info(f"          Z: [{np.min(points[:, 2]):.2f}, {np.max(points[:, 2]):.2f}]")
        w_center = np.average(points, axis=0, weights=centroid_weights)
        logger.info(f"        Weighted center: ({w_center[0]:.2f}, {w_center[1]:.2f}, {w_center[2]:.2f})")
        logger.info(f"        Centroids and weights:")
        for i, (pt, w) in enumerate(zip(points, centroid_weights)):
            logger.info(f"          C{i+1}: ({pt[0]:.2f}, {pt[1]:.2f}, {pt[2]:.2f}); w={w:.3f}")
        logger.info(f"        Total lines processed: {len(line_lengths)}")
    
    # Optional: Filter outlier lines based on direction consistency
    if filter_outliers and len(line_directions) > 3:
        # Calculate average direction
        avg_direction = np.mean(line_directions, axis=0)
        avg_direction /= np.linalg.norm(avg_direction)
        
        # Remove points from lines that deviate too much
        # (Implementation would go here)
    
    # Method: Weighted covariance eigen-decomposition for plane fitting
    if debug:
        logger.debug(f"      [DEBUG] Starting weighted plane fitting with {len(points)} centroids")

    # Weighted mean and covariance
    wsum = float(np.sum(centroid_weights))
    center = np.sum(points * centroid_weights[:, None], axis=0) / wsum
    Xc = points - center
    # Covariance: sum_i w_i * (x_i - c)(x_i - c)^T / sum w_i
    Cov = (Xc.T * centroid_weights) @ Xc / wsum
    evals, evecs = np.linalg.eigh(Cov)
    order = np.argsort(evals)  # ascending
    evals = evals[order]
    evecs = evecs[:, order]
    plane_normal = evecs[:, 0]
    plane_normal /= np.linalg.norm(plane_normal)
    explained_var_ratio = evals / np.sum(evals) if np.sum(evals) > 0 else evals

    if debug:
        logger.debug(f"      [DEBUG] Weighted eigenvalue ratios: {explained_var_ratio}")
        logger.debug(f"      [DEBUG] Weighted plane normal: {plane_normal}")
    
    # Method 2: Unweighted least-squares plane fitting (for comparison/validation)
    # Ax + By + Cz + D = 0
    A = np.column_stack([points, np.ones(len(points))])
    _, _, V = np.linalg.svd(A)
    plane_params = V[-1, :]
    normal_ls = plane_params[:3]
    normal_ls /= np.linalg.norm(normal_ls)

    if debug:
        logger.debug(f"      [DEBUG] Final plane normal: {plane_normal}")
        logger.debug(f"      [DEBUG] Plane center: {center}")
        logger.debug(f"      [DEBUG] LS plane normal: {normal_ls}")
    
    # Calculate plane fit quality (weighted RMS over centroids)
    distances = np.abs((points - center) @ plane_normal)
    if len(distances) > 0:
        rms_distance = float(np.sqrt(np.sum(centroid_weights * distances**2) / np.sum(centroid_weights)))
        max_distance = float(np.max(distances))
    else:
        rms_distance = 0.0
        max_distance = 0.0
    
    # Find closest crystallographic plane
    if debug:
        logger.debug(f"      [DEBUG] RMS distance to fitted plane: {rms_distance:.3f}")
        logger.debug(f"      [DEBUG] Matching to crystallographic planes...")
        
    crystal_plane, confidence, angle_deviation = match_to_crystallographic_plane(
        plane_normal, cascade.get('structure', 'bcc'), c_over_a=_hcp_c_over_a(cascade)
    )
    
    if debug:
        logger.debug(f"      [DEBUG] Best crystallographic match: {crystal_plane}")
        logger.debug(f"      [DEBUG] Confidence: {confidence}, Angle deviation: {angle_deviation:.1f}°")
    
    result = {
        'normal': plane_normal,
        'normal_ls': normal_ls,  # Least-squares normal for comparison
        'center': center,
        'crystal_plane': crystal_plane,
        'plane_indices': crystal_plane['indices'],
        'confidence': confidence,
        'angle_deviation': angle_deviation,
        'rms_distance': rms_distance,
        'max_distance': max_distance,
        'n_points': len(points),  # number of centroids
        'eigenvalues': explained_var_ratio
    }
    if n_survivors:
        result['n_survivors'] = n_survivors
        result['survivor_weight'] = float(survivor_weight)
    
    # Add centroids if requested for visualization
    if return_points:
        result['points'] = points
    
    return result


def match_to_crystallographic_plane(normal, crystal_structure='fcc', c_over_a=None):
    """
    Match a plane normal to the closest low-index crystallographic plane.
    
    Args:
        normal: Unit normal vector
        crystal_structure: Crystal structure ('fcc', 'bcc', 'hcp')
        c_over_a: HCP axial ratio (ideal when None); unused for cubic structures
        
    Returns:
        tuple: (best_plane_dict, confidence, angle_deviation)
    """
    # Define common habit planes for different structures
    habit_planes = {
        'fcc': [
            {'indices': (1,1,1), 'family': '{111}', 'type': 'close-packed'},
            {'indices': (1,0,0), 'family': '{100}', 'type': 'cube'},
            {'indices': (1,1,0), 'family': '{110}', 'type': 'dodecahedral'},
            {'indices': (1,1,2), 'family': '{112}', 'type': 'other'},
            {'indices': (2,2,1), 'family': '{221}', 'type': 'high-index'},
            {'indices': (1,1,3), 'family': '{113}', 'type': 'high-index'},
        ],
        'bcc': [
            {'indices': (1,1,0), 'family': '{110}', 'type': 'close-packed'},
            {'indices': (1,0,0), 'family': '{100}', 'type': 'cube'},
            {'indices': (1,1,2), 'family': '{112}', 'type': 'other'},
            {'indices': (1,1,1), 'family': '{111}', 'type': 'other'},
        ],
        'hcp': [
            # Basal — flat hexagonal planes (interstitial platelets, basal loops)
            {'indices': (0,0,0,1), 'family': '{0001}', 'type': 'basal'},
            # Prismatic (m-planes) — vertical planes containing <a> directions
            {'indices': (1,0,-1,0), 'family': '{10-10}', 'type': 'prismatic'},
            # Second-order prismatic (a-planes) — normal along <11-20>: a pure-edge <a> loop lies here
            {'indices': (1,1,-2,0), 'family': '{11-20}', 'type': 'prismatic_II'},
            # First-order pyramidal (pyramidal I) — contains c+a directions
            {'indices': (1,0,-1,1), 'family': '{10-11}', 'type': 'pyramidal_I'},
            # Second-order pyramidal (pyramidal II) — alternate c+a slip/habit planes
            {'indices': (1,0,-1,2), 'family': '{10-12}', 'type': 'pyramidal_II'},
            # Primary pyramidal — canonical c+a plane often cited in literature
            {'indices': (1,1,-2,3), 'family': '{11-23}', 'type': 'pyramidal_c+a'},
            # Transitional / catch-all pyramidal — relaxed/tilted facets
            {'indices': (1,1,-2,2), 'family': '{11-22}', 'type': 'pyramidal_trans'},
        ]
    }
    
    planes = habit_planes.get(crystal_structure, habit_planes['bcc'])
    best_match = None
    min_angle = float('inf')
    
    for plane in planes:
        if crystal_structure == 'hcp' and len(plane['indices']) == 4:
            # Every symmetry variant of the family, with its true normal for this cell (hcp_plane_variants).
            variants = hcp_plane_variants(plane['indices'])
            equivalent_normals = [hcp_plane_normal(v, c_over_a) for v in variants]
        else:
            variants = None
            # Generate all symmetry-equivalent orientations
            equivalent_normals = generate_equivalent_normals(plane['indices'], crystal_structure)
        # TODO: use geo library angle calculation
        for i_eq, eq_normal in enumerate(equivalent_normals):
            # Calculate angle between normals
            dot_product = np.clip(np.dot(normal, eq_normal), -1.0, 1.0)
            angle = np.arccos(abs(dot_product))  # Use abs for opposite orientations
            angle_degrees = np.degrees(angle)
            
            if angle_degrees < min_angle:
                min_angle = angle_degrees
                best_match = plane.copy()
                best_match['matched_normal'] = eq_normal
                if variants is not None:
                    # HCP: 'indices' stays the family representative; the matched variant is recorded here.
                    best_match['specific_indices'] = variants[i_eq]
                elif len(plane['indices']) == len(eq_normal):
                    best_match['specific_indices'] = tuple(eq_normal * np.array(plane['indices']))
                else:
                    best_match['specific_indices'] = plane['indices']
    
    # Determine confidence based on angle deviation
    if min_angle < 5:
        confidence = 'high'
    elif min_angle < 15:
        confidence = 'medium'
    elif min_angle < 30:
        confidence = 'low'
    else:
        confidence = 'very_low'
    
    return best_match, confidence, min_angle


HCP_IDEAL_C_OVER_A = math.sqrt(8.0 / 3.0)


def hcp_plane_normal(hkil, c_over_a=None):
    """Cartesian unit normal of the Miller-Bravais plane (h k i l) in SAVI's HCP frame: x along
    a1 = 1/3[2-1-10], z along c. The normal is h b1 + k b2 + l b3 of the reciprocal lattice, so it
    depends on c/a (ideal when None)."""
    ca = HCP_IDEAL_C_OVER_A if c_over_a is None else float(c_over_a)
    h, k, _, l = (float(x) for x in hkil)
    n = np.array([h, (h + 2.0 * k) / math.sqrt(3.0), l / ca])
    return n / np.linalg.norm(n)


def hcp_plane_variants(hkil):
    """The distinct planes of the family {h k i l}: permutations of (h, k, i) with either sign of l.
    A plane and its negative are one plane; the variant with l > 0 (or the larger first three indices
    when l = 0) is kept. {0001}: 1, {10-10} and {11-20}: 3, pyramidal families: 6."""
    from itertools import permutations
    h, k, i, l = (int(x) for x in hkil)
    out = []
    for p in sorted(set(permutations((h, k, i))), reverse=True):
        for sign in ((1, -1) if l else (1,)):
            v = (sign * p[0], sign * p[1], sign * p[2], abs(l))
            if l == 0 and v[:3] < tuple(-x for x in v[:3]):
                v = tuple(-x for x in v[:3]) + (0,)
            if v not in out:
                out.append(v)
    return out


def generate_equivalent_normals(indices, crystal_structure, c_over_a=None):
    """
    Generate all symmetry-equivalent normal vectors for given Miller indices.
    
    Args:
        indices: Miller indices tuple
        crystal_structure: Crystal structure
        c_over_a: HCP axial ratio (ideal when None)
        
    Returns:
        list: List of equivalent normal vectors
    """
    if crystal_structure in ['fcc', 'bcc']:
        # Cubic symmetry - 48 operations for general position
        # Simplified: just permutations and sign changes for now
        h, k, l = indices
        equivalents = set()
        
        # All permutations
        for perm in [(h,k,l), (h,l,k), (k,h,l), (k,l,h), (l,h,k), (l,k,h)]:
            # All sign combinations
            for signs in [(1,1,1), (1,1,-1), (1,-1,1), (1,-1,-1),
                         (-1,1,1), (-1,1,-1), (-1,-1,1), (-1,-1,-1)]:
                normal = np.array([perm[i]*signs[i] for i in range(3)])
                if np.linalg.norm(normal) > 0:
                    normal = normal / np.linalg.norm(normal)
                    equivalents.add(tuple(normal))
        
        return [np.array(n) for n in equivalents]
    
    elif crystal_structure == 'hcp':
        if len(indices) == 4:  # Miller-Bravais indices
            return [hcp_plane_normal(v, c_over_a) for v in hcp_plane_variants(indices)]
    
    return [np.array(indices) / np.linalg.norm(indices)]


def calculate_line_segment_tangent(points):
    """
    Calculate tangent vectors for a series of points forming a line.
    
    Args:
        points: Array of 3D points (Nx3)
        
    Returns:
        Array of tangent vectors at each point
    """
    n_points = len(points)
    if n_points < 2:
        return None
    
    tangents = np.zeros((n_points, 3))
    
    # First point: forward difference
    tangents[0] = points[1] - points[0]
    
    # Middle points: central difference
    for i in range(1, n_points - 1):
        tangents[i] = points[i + 1] - points[i - 1]
    
    # Last point: backward difference
    tangents[-1] = points[-1] - points[-2]
    
    # Normalize all tangents
    for i in range(n_points):
        norm = np.linalg.norm(tangents[i])
        if norm > 0:
            tangents[i] /= norm
    
    return tangents


def calculate_loop_tangent_at_segment(line, cascade, cid, segment_index=None):
    """
    Calculate the tangent vector for a line segment considering the loop geometry.
    
    Args:
        line: Line object
        cascade: Cascade data
        cid: Cluster ID
        segment_index: Specific point index (if None, returns average tangent)
        
    Returns:
        Tangent vector or array of tangent vectors
    """
    # Extract points from the line
    points = []
    
    if 'mainPoints' in line:
        for point_info in line['mainPoints']:
            if isinstance(point_info, tuple):
                idx = point_info[1]
            else:
                idx = point_info
            coord = cascade['coords'][cascade['clusters'][cid][idx]][:3]
            points.append(coord)
    
    if len(points) < 2:
        # Fall back to line direction if not enough points
        if 'forceAlign' in line and 'eq' in line['forceAlign']:
            return line['forceAlign']['eq'].t
        return None
    
    points = np.array(points)
    tangents = calculate_line_segment_tangent(points)
    
    if segment_index is not None and 0 <= segment_index < len(tangents):
        return tangents[segment_index]
    else:
        # Return average tangent
        avg_tangent = np.mean(tangents, axis=0)
        return avg_tangent / np.linalg.norm(avg_tangent)


def calculate_line_character(line, habit_plane_normal, burgers_vector=None, cascade=None, cid=None):
    """
    Calculate the screw/edge character of a line segment using local tangent.
    
    Args:
        line: Line object
        habit_plane_normal: Normal vector of the habit plane
        burgers_vector: Burgers vector (if None, inferred from line type)
        cascade: Cascade data (needed for tangent calculation)
        cid: Cluster ID (needed for tangent calculation)
        
    Returns:
        dict: Contains edge_fraction, screw_fraction, and character info
    """
    # Get local line direction (tangent)
    if cascade is not None and cid is not None:
        line_direction = calculate_loop_tangent_at_segment(line, cascade, cid)
    elif 'forceAlign' in line and 'eq' in line['forceAlign']:
        # Fall back to line equation direction
        line_direction = line['forceAlign']['eq'].t
    else:
        return None
    
    if line_direction is None:
        return None
    
    # Normalize vectors
    line_direction = line_direction / np.linalg.norm(line_direction)
    habit_normal = habit_plane_normal / np.linalg.norm(habit_plane_normal)
    
    # Calculate angle between tangent line and plane normal
    # For edge dislocation: line ⊥ to plane normal (line lies in plane)
    # For screw dislocation: line ∥ to plane normal (line perpendicular to plane)
    dot_product = np.clip(np.dot(line_direction, habit_normal), -1.0, 1.0)
    angle_to_normal = np.arccos(abs(dot_product))
    angle_to_plane = np.pi/2 - angle_to_normal  # Angle between line and plane
    
    # Character based on angle to normal (normalized to sum to 1)
    # Pure edge: angle_to_normal = 90° (line in plane)
    # Pure screw: angle_to_normal = 0° (line perpendicular to plane)
    # Use squared components so edge_fraction + screw_fraction == 1
    edge_fraction = float(np.sin(angle_to_normal)**2)
    screw_fraction = float(np.cos(angle_to_normal)**2)
    
    # If Burgers vector is provided, calculate more accurate character
    if burgers_vector is not None:
        b_normalized = burgers_vector / np.linalg.norm(burgers_vector)
        
        # Project Burgers vector onto and perpendicular to line direction
        b_parallel = np.dot(b_normalized, line_direction) * line_direction
        b_perpendicular = b_normalized - b_parallel
        
        screw_component = float(np.linalg.norm(b_parallel))
        edge_component = float(np.linalg.norm(b_perpendicular))
        
        total = screw_component + edge_component
        if total > 0:
            edge_fraction = edge_component / total
            screw_fraction = screw_component / total
    
    return {
        'edge_fraction': edge_fraction,
        'screw_fraction': screw_fraction,
        'angle_to_plane': np.degrees(angle_to_plane),
        'angle_to_normal': np.degrees(angle_to_normal),
        'character': 'edge' if edge_fraction > 0.7 else ('screw' if screw_fraction > 0.7 else 'mixed'),
        'tangent_direction': line_direction.tolist()
    }


def calculate_segment_wise_character(line, habit_plane_normal, cascade, cid, burgers_vector=None):
    """
    Calculate character for each segment of a line.
    
    Args:
        line: Line object
        habit_plane_normal: Normal vector of the habit plane
        cascade: Cascade data
        cid: Cluster ID
        burgers_vector: Burgers vector
        
    Returns:
        list: Character information for each segment
    """
    # Extract points
    points = []
    if 'mainPoints' in line:
        for point_info in line['mainPoints']:
            if isinstance(point_info, tuple):
                idx = point_info[1]
            else:
                idx = point_info
            coord = cascade['coords'][cascade['clusters'][cid][idx]][:3]
            points.append(coord)
    
    if len(points) < 2:
        return []
    
    points = np.array(points)
    tangents = calculate_line_segment_tangent(points)
    
    segment_characters = []
    for i in range(len(points) - 1):
        # Use tangent at midpoint of segment
        mid_tangent = (tangents[i] + tangents[i + 1]) / 2
        mid_tangent /= np.linalg.norm(mid_tangent)
        
        # Calculate character using this tangent
        dot_product = np.clip(np.dot(mid_tangent, habit_plane_normal), -1.0, 1.0)
        angle_to_normal = np.arccos(abs(dot_product))
        
        # Use squared components so edge_fraction + screw_fraction == 1
        edge_fraction = float(np.sin(angle_to_normal)**2)
        screw_fraction = float(np.cos(angle_to_normal)**2)
        
        # If Burgers vector provided, use it
        if burgers_vector is not None:
            b_normalized = burgers_vector / np.linalg.norm(burgers_vector)
            b_parallel = np.dot(b_normalized, mid_tangent) * mid_tangent
            b_perpendicular = b_normalized - b_parallel
            
            screw_component = float(np.linalg.norm(b_parallel))
            edge_component = float(np.linalg.norm(b_perpendicular))
            
            total = screw_component + edge_component
            if total > 0:
                edge_fraction = edge_component / total
                screw_fraction = screw_component / total
        
        # Calculate segment length
        segment_length = np.linalg.norm(points[i + 1] - points[i])
        
        segment_characters.append({
            'segment_index': i,
            'start_point': points[i].tolist(),
            'end_point': points[i + 1].tolist(),
            'tangent': mid_tangent.tolist(),
            'length': segment_length,
            'edge_fraction': edge_fraction,
            'screw_fraction': screw_fraction,
            'character': 'edge' if edge_fraction > 0.7 else ('screw' if screw_fraction > 0.7 else 'mixed')
        })
    
    return segment_characters


def analyze_loop_with_habit_plane(cid, comp_lines, cascade, debug=False, use_segment_wise=True, burgers_orient=None,
                                  survivor_points=None, survivor_weight=0.0):
    """
    Complete analysis of a loop including habit plane and character distribution.
    
    Args:
        cid: Cluster ID
        comp_lines: Component boundary lines
        cascade: Cascade data
        debug: Whether to print debug information
        use_segment_wise: Whether to use segment-wise character analysis
        
    Returns:
        dict: Complete loop analysis results
    """
    # Calculate habit plane with debug info for first loop
    if debug:  # Debug for all loops when enabled
        logger.debug(f"    [DEBUG] Starting habit plane calculation for first loop (cid={cid})")
        logger.debug(f"    [DEBUG] Number of component lines: {len(comp_lines)}")
        
    habit_plane = calculate_habit_plane(comp_lines, cascade, cid, debug=debug,
                                        survivor_points=survivor_points, survivor_weight=survivor_weight)
    
    if habit_plane is None:
        if debug:
            logger.debug(f"    [DEBUG] Habit plane calculation failed for cid={cid}")
        return None
        
    if debug:
        logger.debug(f"    [DEBUG] Habit plane calculation successful for cid={cid}")
        logger.debug(f"    [DEBUG] Raw habit plane data keys: {list(habit_plane.keys())}")
        if 'plane_indices' in habit_plane:
            logger.debug(f"    [DEBUG] Plane indices: {habit_plane['plane_indices']}")
        if 'angle_deviation' in habit_plane:
            logger.debug(f"    [DEBUG] Angle deviation: {habit_plane['angle_deviation']:.1f}°")
    
    # Character analysis moved to interface.py where actual loop segments are available
    if debug:
        fam_hp = habit_plane['crystal_plane']['family']
        conf_hp = habit_plane['confidence']
        dev_hp = habit_plane['angle_deviation']
        rms_hp = habit_plane['rms_distance']
        bdir = burgers_orient
        logger.info(
            f"Loop {cid}: Habit {fam_hp} (conf {conf_hp}, dev={dev_hp:.1f}°, RMS={rms_hp:.3f} Å)"
            + (f", Burgers <{bdir}>")
        )
    
    return {
        'habit_plane': habit_plane
    }
