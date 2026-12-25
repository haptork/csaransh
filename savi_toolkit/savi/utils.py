"""
Utility functions for SaVi dislocation analysis.
"""
import logging
import numpy as np
import math
from math import gcd
from scipy.spatial import ConvexHull
from .geo import Point, Line, Plane


logger = logging.getLogger(__name__)

def _gcd_array(a: np.ndarray) -> int:
    """Compute GCD of all elements in an array."""
    g = 0
    for v in np.abs(a.astype(int)):
        g = gcd(g, int(v))
    return max(g, 1)


def canonicalize_miller(v, apply_gcd=False, apply_rint=False):
    """
    Return canonical [h,k,l] where v and -v become identical.
    
    1. Optionally snap floats to integers
    2. Optionally reduce by gcd
    3. Always flip sign so first non-zero component is positive
    
    Args:
        v: Array-like Miller indices
        apply_gcd: Whether to apply GCD reduction (default False)
        apply_rint: Whether to snap floats to integers (default False)
        
    Returns:
        tuple: Canonicalized Miller indices as integers
    """
    v = np.asarray(v)
    
    # Optionally snap to integers
    if apply_rint and np.issubdtype(v.dtype, np.floating):
        v = np.rint(v)
    v = v.astype(int)

    # Optionally reduce by gcd
    if apply_gcd:
        g = _gcd_array(v)
        v = v // g

    # Always make first non-zero component positive
    nz = np.nonzero(v)[0]
    if nz.size and v[nz[0]] < 0:
        v = -v
    return tuple(v)


def canonicalize_miller_type1(v, apply_gcd=False, apply_rint=False):
    """
    Canonicalize Miller indices for type1 (absolute values only).

    1. Optionally snap floats to integers
    2. Optionally reduce by gcd
    3. Always take absolute values and sort

    Args:
        v: Array-like Miller indices
        apply_gcd: Whether to apply GCD reduction (default False)
        apply_rint: Whether to snap floats to integers (default False)

    Returns:
        tuple: Canonicalized type1 Miller indices
    """
    v = np.asarray(v)

    # Optionally snap to integers
    if apply_rint and np.issubdtype(v.dtype, np.floating):
        v = np.rint(v)
    v = v.astype(int)

    # Optionally reduce by gcd
    if apply_gcd:
        g = _gcd_array(v)
        v = v // g

    # Always take absolute values and sort
    v_abs = np.abs(v)
    v_sorted = tuple(sorted(v_abs))
    return v_sorted


def canonicalize_miller_4index(uvtw, apply_gcd=True):
    """
    Canonicalize 4-index Miller-Bravais direction indices [UVTW] for HCP.

    For HCP directions, we want equivalent directions to have the same canonical form.
    The key insight: the W (c-axis) component determines the Burgers family:
    - W=0: <a> type (basal)
    - W≠0: <c> or <c+a> type

    Canonicalization rules:
    1. Reduce by GCD
    2. Make W non-negative (if W<0, negate all)
    3. If W=0, use (U,V,T) sorted by absolute value for consistency

    Args:
        uvtw: 4-index Miller-Bravais direction [U, V, T, W]
        apply_gcd: Whether to apply GCD reduction

    Returns:
        tuple: Canonicalized 4-index direction
    """
    v = np.asarray(uvtw, dtype=int)

    # Reduce by GCD
    if apply_gcd:
        g = _gcd_array(v)
        if g > 0:
            v = v // g

    U, V, T, W = v

    # Make W non-negative (canonical sign convention)
    if W < 0:
        U, V, T, W = -U, -V, -T, -W

    # If W=0, ensure consistent ordering of basal components
    # Use the signed version with first non-zero positive
    if W == 0:
        if U < 0 or (U == 0 and V < 0) or (U == 0 and V == 0 and T < 0):
            U, V, T = -U, -V, -T

    return (U, V, T, W)


def get_hcp_direction_family(uvtw):
    """
    Get the Burgers vector family for an HCP direction.

    Args:
        uvtw: 4-index Miller-Bravais direction [U, V, T, W]

    Returns:
        str: Family name ('<a>', '<c>', '<c+a>', 'other')
    """
    U, V, T, W = uvtw

    # Check constraint U + V + T = 0
    if U + V + T != 0:
        return 'invalid'

    # Determine family based on indices
    abs_basal = max(abs(U), abs(V), abs(T))
    abs_W = abs(W)

    if abs_W == 0:
        # Pure basal: <a> type like <11-20>/3
        return '<a>'
    elif abs_basal == 0:
        # Pure c-axis: <c> type like <0001>
        return '<c>'
    elif (sorted((abs(U), abs(V), abs(T))) == [0, abs_basal, abs_basal]
          and 2 * abs_W == 3 * abs_basal):
        # Bond half-step 1/6<20-23> = c/2 + p (Frank partial direction)
        return '<c/2+p>'
    else:
        # Mixed: <c+a> type like <11-23>/3
        return '<c+a>'


def format_miller_indices(indices, structure='bcc'):
    """
    Format Miller indices for display.
    
    Args:
        indices: 3-index (uvw) or 4-index (uvtw) Miller indices
        structure: Crystal structure ('bcc', 'fcc', 'hcp')
    
    Returns:
        str: Formatted string like '[1 1 0]' or '[2 -1 -1 3]'
    """
    if indices is None:
        return 'None'
    
    indices = tuple(int(x) for x in indices)
    
    if structure.lower() == 'hcp' and len(indices) == 4:
        # 4-index notation for HCP
        return f'[{indices[0]} {indices[1]} {indices[2]} {indices[3]}]'
    else:
        # 3-index notation
        return f'[{" ".join(str(x) for x in indices)}]'


def get_direction_family_description(matched_direction_name, family=None):
    """
    Get human-readable description for an HCP direction family.
    
    Args:
        matched_direction_name: Name from CrystalPhysics._std_dirs_4idx (e.g., '<10-12>_3')
        family: Optional family code ('<a>', '<c>', '<c+a>')
    
    Returns:
        str: Description like "Basal <a>", "Pyramidal <c+a> Type I", etc.
    """
    if not matched_direction_name:
        if family == '<a>':
            return 'Basal <a>'
        elif family == '<c>':
            return 'c-axis <c>'
        elif family == '<c+a>':
            return 'Pyramidal <c+a>'
        elif family == '<c/2+p>':
            return 'Bond half-step c/2+p'
        return 'Unknown'
    
    name = matched_direction_name.lower()
    
    # Map direction names to descriptions
    if '<a>' in name:
        return 'Basal <a> <11-20>'
    elif '<c>' in name and 'a' not in name:
        return 'c-axis <c> <0001>'
    elif '<10-10>' in name:
        return 'Prismatic <10-10>'
    elif '<10-11>' in name:
        return 'Pyramidal <c+a> Type I <10-11>'
    elif '<10-1-1>' in name:
        return 'Pyramidal <c-a> Type I <10-11>'
    elif '<20-23>' in name:
        return 'Bond half-step c/2+p 1/6<20-23>'
    elif '<10-12>' in name:
        return 'Pyramidal <c+a> Type I 2nd <10-12>'
    elif '<10-1-2>' in name:
        return 'Pyramidal <c-a> Type I 2nd <10-12>'
    # Note: ⟨11-22⟩ removed (degenerate at MD tolerances, 7-10° from ⟨10-11⟩/⟨10-12⟩)
    elif '<c+a>' in name or '<11-23>' in name:
        return 'Pyramidal <c+a> Type II <11-23>'
    elif '<c-a>' in name:
        return 'Pyramidal <c-a> Type II <11-23>'
    else:
        return f'HCP direction {matched_direction_name}'


def miller_4index_equivalent(uvtw1, uvtw2):
    """
    Check if two 4-index HCP directions are crystallographically equivalent.

    Two directions are equivalent if their canonical forms match.

    Args:
        uvtw1, uvtw2: 4-index Miller-Bravais directions

    Returns:
        bool: True if equivalent
    """
    c1 = canonicalize_miller_4index(uvtw1)
    c2 = canonicalize_miller_4index(uvtw2)
    return c1 == c2


def canonicalize_array(arr, for_type1=False):
    """
    Apply canonicalization to an array of Miller indices.
    
    Args:
        arr: Array of Miller indices
        for_type1: If True, use type1 canonicalization (abs+sort), 
                  else use typeSigned canonicalization (sign convention)
    
    Returns:
        Array of canonicalized indices
    """
    arr = np.asarray(arr)
    canonicalize_func = canonicalize_miller_type1 if for_type1 else canonicalize_miller
    
    if arr.ndim == 1:
        # Single Miller index
        return np.array(canonicalize_func(arr))
    else:
        # Array of Miller indices
        out = []
        for row in arr:
            out.append(canonicalize_func(row))
        return np.array(out)


def print_loop_analysis(cascade, cid=None, detailed=True):
    """
    Print detailed analysis of loops with the new parameters.
    
    Args:
        cascade: Cascade data with loop information
        cid: Specific cluster ID to analyze (None for all)
        detailed: Whether to print detailed information
    """
    if 'loops' not in cascade:
        logger.info("No loop data available")
        return

    loops_data = cascade['loops']
    
    if cid is not None:
        # Analyze specific cluster
        if str(cid) not in loops_data:
            logger.info(f"No loops found for cluster {cid}")
            return
        loops_data = {str(cid): loops_data[str(cid)]}
    
    logger.info("=== Loop Analysis ===\n")
    
    for cluster_id, loops in loops_data.items():
        logger.info(f"Cluster {cluster_id}:")
        logger.info(f"  Number of loops: {len(loops)}")
        
        for i, loop in enumerate(loops):
            logger.info(f"\n  Loop {i+1}:")
            logger.info(f"    Significance: {'Yes' if loop.get('is_significant', True) else 'No'}")
            logger.info(f"    Orientation: {loop.get('orient', 'N/A')}")
            logger.info(f"    Number of points: {len(loop.get('points', []))}")
            
            # Original parameter
            logger.info(f"    Actual perimeter: {loop.get('length', 0):.3f} Å")
            
            # New parameters
            hull_area = loop.get('hull_area', 0)
            logger.info(f"    Hull area: {hull_area:.3f} Ų")
            
            # Circular approximation parameters
            logger.info(f"    Circular approximation (same area):")
            logger.info(f"      - Circumference: {loop.get('circular_length', 0):.3f} Å")
            logger.info(f"      - Diameter: {loop.get('circular_diameter', 0):.3f} Å")
            
            # Maximum diameter
            logger.info(f"    Maximum diameter (farthest points): {loop.get('max_diameter', 0):.3f} Å")
            
            # Ratios for shape analysis
            if loop.get('circular_length', 0) > 0:
                perimeter_ratio = loop.get('length', 0) / loop.get('circular_length', 0)
                logger.info(f"    Perimeter ratio (actual/circular): {perimeter_ratio:.3f}")
                logger.info(f"      (1.0 = perfect circle, >1.0 = elongated)")
            
            if loop.get('circular_diameter', 0) > 0:
                aspect_ratio = loop.get('max_diameter', 0) / loop.get('circular_diameter', 0)
                logger.info(f"    Aspect ratio (max diameter/circular diameter): {aspect_ratio:.3f}")
                logger.info(f"      (1.0 = circular, >1.0 = elongated)")
        
        if detailed and len(loops) > 1:
            # Cluster-level statistics
            logger.info(f"\n  Cluster Summary:")
            lengths = [loop.get('length', 0) for loop in loops]
            circular_lengths = [loop.get('circular_length', 0) for loop in loops]
            max_diameters = [loop.get('max_diameter', 0) for loop in loops]
            hull_areas = [loop.get('hull_area', 0) for loop in loops]
            
            logger.info(f"    Average actual perimeter: {np.mean(lengths):.3f} Å")
            logger.info(f"    Average circular perimeter: {np.mean(circular_lengths):.3f} Å")
            logger.info(f"    Average max diameter: {np.mean(max_diameters):.3f} Å")
            logger.info(f"    Average hull area: {np.mean(hull_areas):.3f} Ų")
        
        logger.info("\n" + "-"*50)


def get_loop_dataframe(cascade):
    """
    Extract loop data into a pandas DataFrame for easier analysis.
    
    Args:
        cascade: Cascade data with loop information
        
    Returns:
        pandas DataFrame with loop parameters
    """
    try:
        import pandas as pd
    except ImportError:
        logger.info("pandas is required for this function")
        return None
    
    if 'loops' not in cascade:
        return pd.DataFrame()

    loop_records = []

    for cluster_id, loops in cascade['loops'].items():
        for loop_idx, loop in enumerate(loops):
            record = {
                'cluster_id': cluster_id,
                'loop_index': loop_idx,
                'is_significant': loop.get('is_significant', True),
                'orientation': loop.get('orient', None),
                'num_points': len(loop.get('points', [])),
                'perimeter': loop.get('length', 0),
                'hull_area': loop.get('hull_area', 0),
                'circular_length': loop.get('circular_length', 0),
                'circular_diameter': loop.get('circular_diameter', 0),
                'max_diameter': loop.get('max_diameter', 0),
            }
            
            # Calculate derived metrics
            if record['circular_length'] > 0:
                record['perimeter_ratio'] = record['perimeter'] / record['circular_length']
            else:
                record['perimeter_ratio'] = None
                
            if record['circular_diameter'] > 0:
                record['aspect_ratio'] = record['max_diameter'] / record['circular_diameter']
            else:
                record['aspect_ratio'] = None
            
            loop_records.append(record)
    
    return pd.DataFrame(loop_records)


def compare_loop_shapes(cascade):
    """
    Compare loop shapes using the new parameters to identify patterns.
    
    Args:
        cascade: Cascade data with loop information
    """
    df = get_loop_dataframe(cascade)
    if df is None or df.empty:
        logger.info("No loop data available for comparison")
        return
    
    logger.info("=== Loop Shape Analysis ===\n")
    
    # Categorize loops based on shape metrics
    circular_threshold = 1.1  # Within 10% of circular
    elongated_threshold = 1.3  # More than 30% deviation
    
    circular_loops = df[df['perimeter_ratio'] <= circular_threshold]
    moderately_elongated = df[(df['perimeter_ratio'] > circular_threshold) & 
                              (df['perimeter_ratio'] <= elongated_threshold)]
    highly_elongated = df[df['perimeter_ratio'] > elongated_threshold]
    
    logger.info(f"Shape Distribution:")
    logger.info(f"  Circular (ratio ≤ {circular_threshold}): {len(circular_loops)} loops")
    logger.info(f"  Moderately elongated ({circular_threshold} < ratio ≤ {elongated_threshold}): {len(moderately_elongated)} loops")
    logger.info(f"  Highly elongated (ratio > {elongated_threshold}): {len(highly_elongated)} loops")
    
    if not df.empty:
        logger.info(f"\nOverall Statistics:")
        logger.info(f"  Mean perimeter ratio: {df['perimeter_ratio'].mean():.3f}")
        logger.info(f"  Mean aspect ratio: {df['aspect_ratio'].mean():.3f}")
        logger.info(f"  Mean hull area: {df['hull_area'].mean():.3f} Ų")
        logger.info(f"  Mean max diameter: {df['max_diameter'].mean():.3f} Å")
        
        # Group by significance
        if 'is_significant' in df.columns:
            logger.info(f"\nBy Significance:")
            for sig in [True, False]:
                sig_df = df[df['is_significant'] == sig]
                if not sig_df.empty:
                    logger.info(f"  {'Significant' if sig else 'Non-significant'} loops:")
                    logger.info(f"    Count: {len(sig_df)}")
                    logger.info(f"    Mean perimeter ratio: {sig_df['perimeter_ratio'].mean():.3f}")
                    logger.info(f"    Mean aspect ratio: {sig_df['aspect_ratio'].mean():.3f}")
                    logger.info(f"    Mean area: {sig_df['hull_area'].mean():.3f} Ų")

def project_onto_plane(points, normal, point_on_plane):
    """
    Project points onto a plane defined by normal and point_on_plane.
    
    Args:
        points: Array of points to project
        normal: Normal vector to the plane
        point_on_plane: A point on the plane
        
    Returns:
        2D coordinates of projected points
    """
    # Create an orthogonal basis
    normal = np.asarray(normal, dtype=float)
    if normal.shape != (3,) or not np.isfinite(normal).all() or not np.any(normal):
        raise ValueError('Projection normal must be a finite nonzero 3-vector')
    with np.errstate(over='ignore', under='ignore'):
        magnitude = np.linalg.norm(normal)
    if not np.isfinite(magnitude) or magnitude == 0:
        normal = normal / np.max(np.abs(normal))
        magnitude = np.linalg.norm(normal)
    normal = normal / magnitude
    # Both signs of an axial normal must have a non-degenerate basis.
    arbitrary_vector = np.array([1., 0., 0.])
    if np.linalg.norm(np.cross(normal, arbitrary_vector)) < 1e-6:
        arbitrary_vector = np.array([0., 1., 0.])
    tangent = np.cross(normal, arbitrary_vector)
    tangent = tangent / np.linalg.norm(tangent)
    bitangent = np.cross(normal, tangent)

    # Transform matrix
    transform = np.column_stack([tangent, bitangent])

    # Project points onto the 2D plane
    points_relative = points - point_on_plane
    projected_points = points_relative @ transform

    return projected_points

def plot_convex_hull(points_2d):
    """
    Plot the convex hull of a set of 2D points.
    
    Args:
        points_2d: 2D array of points
    """
    import matplotlib.pyplot as plt
    hull = ConvexHull(points_2d)
    plt.plot(points_2d[:,0], points_2d[:,1], 'o')
    for simplex in hull.simplices:
        plt.plot(points_2d[simplex, 0], points_2d[simplex, 1], 'k-')
    plt.show()

def componentDefectSizes(comp, lines):
    """
    Calculate the total defect count in a component.
    
    Args:
        comp: Component to analyze
        lines: List of lines
        
    Returns:
        Total defect count
    """
    sz = 0
    for lnIndex in comp:
        if lnIndex < len(lines) and 'defectCount' in lines[lnIndex]:
            sz += lines[lnIndex]['defectCount']
    return sz

def linesSizes(lines):
    """
    Calculate the total defect count in a list of lines.
    
    Args:
        lines: List of lines
        
    Returns:
        Total defect count
    """
    sz = 0
    for ln in lines:
        if 'defectCount' in ln:
            sz += ln['defectCount']
    return sz

def makeSerializable(result2):
    """
    Convert numpy arrays to lists for JSON serialization.
    
    Args:
        result2: Result to make serializable
        
    Returns:
        Serializable version of result2
    """
    for res in result2:
        for li in res:
            li[2] = li[2].tolist()
    return result2

def getTotalLines(clusterLines):
    """
    Count the total number of active lines in a cluster.
    
    Args:
        clusterLines: List of lines in a cluster
        
    Returns:
        Total number of active lines
    """
    totalLines = 0
    for i, line in enumerate(clusterLines):
        if 'parent' in line or 'del' in line: continue
        totalLines += 1
    return totalLines

def qualifyCycle(indices, attrs, latticeConst):
    """
    Check if a cycle qualifies as a ring based on specific criteria.
    
    Args:
        indices: Indices of the cycle
        attrs: Attributes dictionary
        latticeConst: Lattice constant
        
    Returns:
        Boolean indicating if cycle qualifies
    """
    if len(indices) > 3: return False
    for i in indices:
        if attrs['nPoints'][i] > 3:
            return False
    return True

def lineDist(a, b):
    """
    Calculate distances between two lines.
    
    Args:
        a: First line
        b: Second line
        
    Returns:
        Tuple of (angle, distance_to_r, distance_to_r2)
    """
    angleBetween = a['eq'].angle_to(b['eq'])
    return (angleBetween, a['eq'].distance_to(Point(b['eq'].r)), a['eq'].distance_to(Point(b['eq'].r2)))

def makeLatticeGroups(cascade):
    """
    Create triads and pairs from cascade co-defects.

    `co_defects` is encoded as cumulative end boundaries of lattice-site
    groups. We decode groups as [pre, cur) segments:
    - segment size 2 -> pair
    - segment size >=3 -> triad-like group (dumbbell seed)
    
    Args:
        cascade: Cascade data
        
    Returns:
        Tuple of (triads, pairs)
    """
    triads = {}
    pairs = {}
    pre = 0
    
    for cur in cascade['co_defects']:
        # Decode one [pre, cur) segment at a time.
        if (cur - pre) == 2:
            pairs[pre + 1] = pre
        elif (cur - pre) > 2:
            triads[pre + 2] = (pre, pre + 1)
        pre = cur
    
    return triads, pairs

def alpha_shape(points, alpha):
    """
    Compute the alpha shape (concave hull) of a set of points.
    
    Args:
        points: Nx2 array of points
        alpha: alpha value to influence the gooeyness of the border.
               Smaller numbers mean more gooey, larger numbers mean more convex
    
    Returns:
        vertices: indices of vertices that form the alpha shape
    """
    from scipy.spatial import Delaunay
    
    if len(points) < 4:
        # Not enough points for a concave hull, return points for a simple polygon
        return np.arange(len(points))
    
    # Compute the Delaunay triangulation
    tri = Delaunay(points)
    
    # Find edges that are on the boundary of the alpha shape
    edges = set()
    edge_points = []
    
    # For each Delaunay triangle
    for ia, ib, ic in tri.simplices:
        pa = points[ia]
        pb = points[ib]
        pc = points[ic]
        
        # Compute circumradius
        a = np.sqrt(np.sum((pa - pb)**2))
        b = np.sqrt(np.sum((pb - pc)**2))
        c = np.sqrt(np.sum((pc - pa)**2))
        s = (a + b + c) / 2.0
        area = np.sqrt(s * (s - a) * (s - b) * (s - c))
        circum_r = a * b * c / (4.0 * area) if area > 0 else float('inf')
        
        # If the circumradius is less than alpha, add all three edges of the triangle
        if circum_r < alpha:
            add_edge(edges, edge_points, ia, ib)
            add_edge(edges, edge_points, ib, ic)
            add_edge(edges, edge_points, ic, ia)
    
    # Find the boundary edges
    boundary_edges = set()
    for i, j in edges:
        if (j, i) not in edges:
            boundary_edges.add((i, j))
    
    # Organize the boundary edges into a sequential order
    if not boundary_edges:
        # If no boundary edges, fall back to convex hull
        return np.arange(len(points))
    
    # Start with an arbitrary boundary edge
    boundary_edge = list(boundary_edges)[0]
    boundary_vertices = [boundary_edge[0], boundary_edge[1]]
    boundary_edges.remove(boundary_edge)
    
    # Keep adding vertices that connect to the last vertex
    while boundary_edges:
        last_vertex = boundary_vertices[-1]
        for edge in boundary_edges:
            if edge[0] == last_vertex:
                boundary_vertices.append(edge[1])
                boundary_edges.remove(edge)
                break
            elif edge[1] == last_vertex:
                boundary_vertices.append(edge[0])
                boundary_edges.remove(edge)
                break
        else:
            # If we can't find a connecting edge, we've completed a closed loop
            # or there are disconnected segments
            break
    
    return np.array(boundary_vertices)

def add_edge(edges, edge_points, i, j):
    """
    Add an edge between the i-th and j-th points if not in edges already.
    """
    if (i, j) in edges or (j, i) in edges:
        # Edge already exists
        return
    
    edges.add((i, j))
    edge_points.append(i)
    edge_points.append(j)

def compute_polygon_area(points):
    """
    Compute the area of a polygon using the shoelace formula.
    
    Args:
        points: Nx2 array of points forming a polygon
        
    Returns:
        Area of the polygon
    """
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

def inflate_loop_curve(points, normal_vector, inflation_factor=0.2):
    """
    Inflate a curve by offsetting points along the perpendicular direction.
    
    Args:
        points: Array of 3D points forming the curve
        normal_vector: Normal vector to the plane containing the loop
        inflation_factor: Amount of inflation (in Angstroms)
        
    Returns:
        Inflated points array
    """
    if len(points) < 3:
        return np.array(points)
    
    # Convert to numpy array if not already
    points_array = np.array(points)
    normal_vector = np.array(normal_vector)
    normal_vector = normal_vector / np.linalg.norm(normal_vector)  # Normalize
    
    # Calculate local curve normals (approximation)
    inflated_points = np.zeros_like(points_array)
    
    # For closed loops
    is_closed = np.allclose(points_array[0], points_array[-1])
    
    for i in range(len(points_array)):
        # Get neighboring points considering loop closure
        prev_idx = (i - 1) % (len(points_array) - 1) if is_closed else max(0, i - 1)
        next_idx = (i + 1) % (len(points_array) - 1) if is_closed and i == len(points_array) - 1 else min(len(points_array) - 1, i + 1)
        
        # Calculate tangent vector (using central difference if possible)
        if prev_idx != i and next_idx != i:
            tangent = points_array[next_idx] - points_array[prev_idx]
        elif prev_idx != i:
            tangent = points_array[i] - points_array[prev_idx]
        else:
            tangent = points_array[next_idx] - points_array[i]
            
        tangent = tangent / np.linalg.norm(tangent)
        
        # Calculate local normal (perpendicular to both tangent and global normal)
        local_normal = np.cross(tangent, normal_vector)
        local_normal = local_normal / np.linalg.norm(local_normal)
        
        # Offset point along the local normal direction
        inflated_points[i] = points_array[i] + local_normal * inflation_factor
    
    return inflated_points

def unwrap_coordinates_nocurve(points, box_size):
    """
    Unwrap coordinates across periodic boundaries to ensure continuous structures.
    
    Args:
        points: Array of 3D points
        box_size: Size of the simulation box (either scalar or [x,y,z])
        
    Returns:
        Unwrapped coordinates
    """
    if len(points) < 2:
        return np.array(points)
    
    # Handle different box_size formats
    if isinstance(box_size, (int, float)):
        box_size = np.array([box_size, box_size, box_size])
    else:
        box_size = np.array(box_size)
    
    # Convert to numpy array if not already
    points_array = np.array(points)
    unwrapped = np.copy(points_array)
    
    # Start with the first point as reference
    for i in range(1, len(points_array)):
        # Calculate the difference between current point and previous point
        diff = points_array[i] - unwrapped[i-1]
        
        # Check each dimension for periodic boundary crossing
        for dim in range(3):
            # If the absolute difference is more than half the box size,
            # it likely crossed a boundary
            if abs(diff[dim]) > 0.5 * box_size[dim]:
                # Adjust by adding/subtracting one box length in the appropriate direction
                if diff[dim] > 0:
                    unwrapped[i, dim] = points_array[i, dim] - box_size[dim]
                else:
                    unwrapped[i, dim] = points_array[i, dim] + box_size[dim]
            else:
                unwrapped[i, dim] = points_array[i, dim]
    
    return unwrapped

def unwrap_coordinates(points, box_size):
    """
    Unwrap coordinates across periodic boundaries to ensure continuous structures.
    This implementation uses a shortest path approach that maintains local connectivity.
    
    Args:
        points: Array of 3D points
        box_size: Size of the simulation box (either scalar or [x,y,z])
        
    Returns:
        Unwrapped coordinates
    """
    if len(points) < 2:
        return np.array(points)
    
    # Handle different box_size formats
    if isinstance(box_size, (int, float)):
        box_size = np.array([box_size, box_size, box_size])
    else:
        box_size = np.array(box_size)
    
    # Convert to numpy array if not already
    points_array = np.array(points)
    unwrapped = np.copy(points_array)
    
    # The idea is to:
    # 1. Start with the first point as reference
    # 2. For each subsequent point, see if it's closer when wrapped
    # 3. Apply wrapping only to that point
    # 4. Update reference for next comparison
    
    for i in range(1, len(points_array)):
        # Calculate the difference between current point and previous unwrapped point
        diff = points_array[i] - unwrapped[i-1]
        
        # Check each dimension for boundary crossing
        for dim in range(3):
            half_box = box_size[dim] / 2.0
            
            # If the absolute difference is more than half the box size,
            # it likely crossed a boundary
            if abs(diff[dim]) > half_box:
                # Adjust by adding/subtracting one box length in the appropriate direction
                if diff[dim] > 0:
                    unwrapped[i, dim] = points_array[i, dim] - box_size[dim]
                else:
                    unwrapped[i, dim] = points_array[i, dim] + box_size[dim]
            else:
                # Keep original value
                unwrapped[i, dim] = points_array[i, dim]

    return unwrapped


# ---------------------------------------------------------------------------
# Profiler & serialization helpers (moved from example scripts)
# ---------------------------------------------------------------------------

import time as _time


class Profiler:
    """Lightweight execution-time profiler."""

    def __init__(self, enabled=False):
        self.enabled = enabled
        self.timings = {}
        self.start_times = {}
        self.total_start = None

    def start_total_timer(self):
        if self.enabled:
            self.total_start = _time.time()

    def start(self, name):
        if self.enabled:
            self.start_times[name] = _time.time()

    def end(self, name):
        if self.enabled and name in self.start_times:
            duration = _time.time() - self.start_times[name]
            self.timings[name] = duration
            logger.info(f"[{name}] took {duration:.4f}s")

    def print_summary(self):
        if self.enabled:
            logger.info("\n=== Profiling Summary ===")
            if self.total_start:
                total_time = _time.time() - self.total_start
                logger.info(f"Total Execution Time: {total_time:.4f}s")
            logger.info("-" * 30)
            for name, duration in self.timings.items():
                logger.info(f"{name:<20}: {duration:.4f}s")
            logger.info("=" * 30)


def convert_numpy_types(obj):
    """Recursively convert numpy types and custom objects to native Python types."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_numpy_types(item) for item in obj)
    elif hasattr(obj, '__dict__'):
        return convert_numpy_types(obj.__dict__)
    elif isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    else:
        return str(obj)


def parse_indices(indices_str, total_count):
    """Parse index string like 'all', 'count-5', '0,1,5', '0-10' into a list."""
    if not indices_str or indices_str.lower() == 'none':
        return []
    if indices_str.lower() == 'all':
        return list(range(total_count))

    indices = set()
    parts = indices_str.split(',')
    for part in parts:
        part = part.strip()
        if part.startswith('every-'):
            try:
                step = int(part.split('-')[1])
                indices.update(range(0, total_count, step))
            except ValueError:
                pass
        elif part.startswith('count-'):
            try:
                count = int(part.split('-')[1])
                if total_count > 0 and count > 0:
                    if count >= total_count:
                        indices.update(range(total_count))
                    else:
                        idxs = np.linspace(0, total_count - 1, count, dtype=int)
                        indices.update(idxs)
            except ValueError:
                pass
        elif '-' in part and not part.startswith('-'):
            try:
                start, end = map(int, part.split('-'))
                indices.update(range(start, end + 1))
            except ValueError:
                pass
        else:
            try:
                idx = int(part)
                if 0 <= idx < total_count:
                    indices.add(idx)
            except ValueError:
                pass

    return sorted(list(indices))
