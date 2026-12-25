import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from sklearn.neighbors import NearestNeighbors

from .geo import Point, Line, Plane, abs2
from .utils import (lineDist, canonicalize_miller_type1, canonicalize_miller, canonicalize_miller_4index,
                   get_hcp_direction_family, format_miller_indices, get_direction_family_description)
from .crystal_constants import (get_nn_distances, get_structure, get_disttol_multiplier,
                               get_angular_tolerances, MILLER_BASE_FACTOR, MILLER_TOTAL_FACTOR)
from .crystal_physics import (CrystalPhysics, get_crystal_physics,
                             canonicalize_type4, format_type4, family_code_from_line)

# Global crystal physics instance (set when processing cascade)
_current_crystal_physics = None


def set_crystal_physics(cascade):
    """Set the current crystal physics instance for this cascade."""
    global _current_crystal_physics
    _current_crystal_physics = get_crystal_physics(cascade)


def get_current_crystal_physics(cascade=None):
    """Get the current crystal physics instance, creating if needed."""
    global _current_crystal_physics
    if cascade is not None and str(cascade.get('structure', '')).lower() == 'hcp':
        # A supplied HCP frame is authoritative. Reusing the preceding frame's
        # measured c is incorrect even when the basal repeat is unchanged.
        _current_crystal_physics = get_crystal_physics(cascade)
        return _current_crystal_physics
    if _current_crystal_physics is None and cascade is not None:
        _current_crystal_physics = get_crystal_physics(cascade)
    return _current_crystal_physics


def getSymmetricPlaneAngle(line, cascade=None):
    """
    Calculate angles between a line and standard crystallographic planes.

    For HCP: Uses Basal, Prismatic planes via reciprocal space
    For Cubic: Uses {100} family planes

    Args:
        line: The line to analyze
        cascade: Cascade data (optional, for structure info)

    Returns:
        Array of angles to standard planes
    """
    cp = get_current_crystal_physics(cascade)

    if cp is not None and cp.structure == 'hcp':
        # HCP: Use proper crystallographic planes from CrystalPhysics
        # Get line direction as Cartesian vector
        line_dir = np.array(line.t)

        # Calculate angles to standard HCP planes
        angles = []
        for plane_name in ['Basal', 'Prism_1', 'Prism_2']:
            if plane_name in cp._std_planes_cart:
                plane_normal = cp._std_planes_cart[plane_name]
                # Angle between line and plane = 90 - angle between line and normal
                dot = np.clip(np.abs(np.dot(line_dir, plane_normal)), 0, 1)
                angle_to_normal = np.degrees(np.arccos(dot))
                angle_to_plane = 90 - angle_to_normal
                angles.append(abs(angle_to_plane))
            else:
                angles.append(0.0)
        return angles
    else:
        # Cubic: Use original hardcoded planes
        stdPlanes = [
            Plane(Point(0.0, 0.0, 0.0), Point(0.0, 2.0, 5.0), Point(0.0, 4.0, 9.0)),
            Plane(Point(0.0, 0.0, 0.0), Point(1.0, 0.0, 4.0), Point(4.0, 0.0, 5.0)),
            Plane(Point(0.0, 0.0, 0.0), Point(1.0, 2.0, 0.0), Point(3.0, 4.0, 0.0))
        ]
        return [plane.angle_to(line) for plane in stdPlanes]


def calculate_miller_tolerances(milDir, structure, latticeConst, lattice_params=None):
    """
    Calculate lattice-parameter-scaled tolerances for Miller index matching.

    milErrTol = MILLER_BASE_FACTOR * a0_in_that_direction (for worst direction)
    milErrTotTol = sum(MILLER_BASE_FACTOR * a0_in_each_direction) * MILLER_TOTAL_FACTOR

    Args:
        milDir: Miller indices (can be 3-index or normalized direction)
        structure: 'bcc', 'fcc', or 'hcp'
        latticeConst: Lattice constant (a parameter)
        lattice_params: Dict with 'a' and 'c' for HCP

    Returns:
        (milErrTol, milErrTotTol)
    """
    base_factor = MILLER_BASE_FACTOR

    milDir_abs = np.abs(milDir)

    if structure == 'hcp' and lattice_params:
        a = lattice_params.get('a', latticeConst)
        c = lattice_params.get('c', latticeConst * 1.593)

        # For HCP: milDir is [u, v, w] in Cartesian-aligned basis
        # u, v components scale with 'a', w component scales with 'c'
        # Normalize to get the relative contributions
        if np.sum(milDir_abs) > 0:
            norm_dir = milDir_abs / np.sum(milDir_abs)
        else:
            norm_dir = milDir_abs

        # Effective lattice spacing for each component
        # u, v directions: a parameter
        # w direction: c parameter
        spacings = np.array([a, a, c])

        # Calculate per-direction tolerances
        tol_per_dir = base_factor * spacings * norm_dir

        milErrTol = np.max(tol_per_dir)  # Worst direction
        milErrTotTol = np.sum(tol_per_dir) * MILLER_TOTAL_FACTOR  # Total with safety factor
    else:
        # Cubic: all directions use same lattice parameter
        a = latticeConst
        spacings = np.array([a, a, a])

        if np.sum(milDir_abs) > 0:
            norm_dir = milDir_abs / np.sum(milDir_abs)
        else:
            norm_dir = milDir_abs

        tol_per_dir = base_factor * spacings * norm_dir

        milErrTol = np.max(tol_per_dir)
        milErrTotTol = np.sum(tol_per_dir) * MILLER_TOTAL_FACTOR

    return milErrTol, milErrTotTol


def forceAlign(line, cascade=None, exclude_families=()):
    """
    Analyze a line's alignment with crystallographic directions.

    PLAN 1: Uses CrystalPhysics for proper metric tensor calculations.
    For HCP, converts Cartesian direction to proper Miller-Bravais indices
    using the metric tensor and reciprocal basis.

    For HCP: Uses angular matching as PRIMARY method to ensure parallel lines
    get the same crystallographic direction. This is more robust than index-error
    based matching because HCP has anisotropic lattice parameters.

    Args:
        line: Line to analyze
        cascade: Cascade data (optional, for structure info)

    Returns:
        Dictionary with alignment information including:
        - type, type1, typeSigned: 3-index representations
        - type4, type4_canonical: 4-index representations (HCP only)
        - burgers_family: '<a>', '<c>', '<c+a>' (HCP only)
    """
    cp = get_current_crystal_physics(cascade)
    structure = cp.structure if cp else 'bcc'
    # Get structure-specific tolerances
    ang_tols = get_angular_tolerances(structure)

    # For HCP, use larger angular tolerance to ensure parallel lines match
    # This is critical because HCP has anisotropic lattice (a ≠ c)
    if structure == 'hcp':
        angular_tol = ang_tols.get('forceAlign_tol', 20) + 5  # More permissive for HCP
    else:
        angular_tol = ang_tols.get('forceAlign_tol', 18)

    # Calculate lattice-parameter-scaled tolerances
    # These will be updated after we determine the Miller direction
    milErrTol = 0.20  # Default for cubic
    milErrTotTol = 0.35  # Default for cubic

    # Get Cartesian direction vector
    cart_direction = line.r - line.r2
    divP = np.max(np.abs(cart_direction))

    if divP < 1e-9:
        result = {
            "type": (0, 0, 0), 'type1': (0, 0, 0), 'dir': (0.0, 0.0),
            'eq': line, 'angles': (0.0, 0.0), 'err': (False, 0.0, 0.0, 0.0),
            'structure': structure
        }
        if structure == 'hcp':
            result['type4'] = (0, 0, 0, 0)
            result['type4_canonical'] = (0, 0, 0, 0)
            result['burgers_family'] = 'unknown'
        return result

    # Use CrystalPhysics for proper crystallographic analysis
    if cp is not None:
        # For HCP: First try angular matching to standard directions
        # This ensures parallel lines get the SAME direction
        if structure == 'hcp':
            match_result = cp.match_direction(cart_direction, tolerance_deg=angular_tol)

            if match_result['matched']:
                # Use the matched standard direction's indices
                indices_4 = match_result['indices']
                indices_3 = cp._4_to_3_direction(indices_4)
                milErrSum = match_result['angle_error'] / 90.0  # Normalize to [0,1]
                perfect = True
                angErr = match_result['angle_error']
            else:
                # Fall back to Miller index finding
                # Use robust search params (max_scale=36 is new default, milErrTol was tolerance)
                miller_result = cp.find_miller_indices(cart_direction, max_scale=36, tol=milErrTol)
                indices_3 = miller_result['indices_3']
                indices_4 = miller_result.get('indices_4', cp._3_to_4_direction(indices_3))
                milErrSum = miller_result['error']
                perfect = miller_result['perfect']
                angErr = milErrSum * 30  # Approximate angle error

            # Get Burgers family from 4-index
            burgers_family = get_hcp_direction_family(indices_4)
            family_description = match_result.get('family') if match_result.get('matched') else 'unknown'

            # Build aligned line
            p1 = Point(line.r)
            aligned_cart = cp.direction_to_cartesian(indices_3)
            if np.linalg.norm(aligned_cart) > 1e-9:
                pMil = Point(p1.r - aligned_cart * divP)
                if abs2(p1.r - pMil.r) > 0.0001:
                    lineN = Line(p1, pMil)
                else:
                    lineN = line
            else:
                lineN = line

            # Build canonical forms
            # Build canonical forms - PLAN 1: Use 4-index for HCP
            indices_4_arr = np.array(indices_4)
            # Use 4-index for type1/typeSigned to ensure proper group matching
            milFam = canonicalize_miller_type1(indices_4_arr, apply_gcd=True)
            milFamOne = canonicalize_miller_type1(indices_4_arr, apply_gcd=True, apply_rint=True)
            
            # Use canonical 4-index for typeSigned
            type4_canonical = canonicalize_type4(indices_4)
            milFamSigned = type4_canonical
            
            # Format string using new helper
            type4_str = format_type4(type4_canonical)

            # For HCP: store full direction vector (do NOT sort or take abs - orientation matters!)
            # For BCC: the old sorted/abs approach was fine (only magnitude matters)
            rawDir = tuple(map(lambda x: round(x, 2), (cart_direction / divP)))

            # Get family code using shared helper
            fam_code = family_code_from_line({'burgers_family': burgers_family}, structure='hcp')

            result = {
                "type": milFam,
                'type1': milFamOne,
                'typeSigned': milFamSigned, # Now 4-index for HCP
                'type4': tuple(int(x) for x in indices_4),
                'type4_canonical': type4_canonical,
                'type4_str': type4_str,
                'family_description': family_description,
                'dir': rawDir,
                'eq': lineN,
                'angles': [0.0, 0.0, 0.0],
                'err': (perfect, milErrSum, 0.0, angErr),
                'structure': structure,
                'burgers_family': burgers_family,
                'family_code': fam_code,
                'family_description': get_direction_family_description(
                    match_result.get('name') if match_result['matched'] else None, 
                    burgers_family
                )
            }

            if match_result['matched']:
                result['matched_direction'] = match_result['name']

            return result

        else:
            # Non-HCP (cubic): prefer angular matching against the full
            # template set (includes <112>, <221>) over find_miller_indices,
            # which with small max_scale collapses fractional FCC partial
            # directions onto coarse <111>/<110>/<100> bins.
            match_result = cp.match_direction(cart_direction, tolerance_deg=angular_tol,
                                              exclude_families=exclude_families)

            if match_result['matched']:
                indices_3 = tuple(int(x) for x in match_result['indices'])
                milErrSum = match_result['angle_error'] / 90.0
                perfect = True
                burgers_info = cp.get_burgers_family(indices_3)
            else:
                miller_result = cp.find_miller_indices(cart_direction, max_scale=6, tol=milErrTol)
                indices_3 = miller_result['indices_3']
                milErrSum = miller_result['error']
                perfect = miller_result['perfect']
                burgers_info = cp.get_burgers_family(indices_3)

            # Build aligned line using proper crystallographic direction
            p1 = Point(line.r)
            if perfect and match_result['matched']:
                matched_cart = cp.direction_to_cartesian(match_result['indices'])
                pMil = Point(p1.r - matched_cart * divP)
                lineN = Line(p1, pMil)
                angErr = match_result['angle_error']
            else:
                aligned_cart = cp.direction_to_cartesian(indices_3)
                pMil = Point(p1.r - aligned_cart * divP)
                if abs2(p1.r - pMil.r) > 0.0001:
                    lineN = Line(p1, pMil)
                    angErr = np.degrees(np.arccos(np.clip(
                        np.abs(np.dot(cart_direction / divP, aligned_cart)), 0, 1)))
                else:
                    lineN = line
                    angErr = 0.0

            # Build canonical forms
            milFam = canonicalize_miller_type1(np.array(indices_3), apply_gcd=True)
            milFamOne = canonicalize_miller_type1(np.array(indices_3), apply_gcd=True, apply_rint=True)
            milFamSigned = canonicalize_miller(np.array(indices_3), apply_gcd=True)

            # For BCC/FCC: sorted/abs is fine (only magnitude matters, not sign/order)
            rawDir = tuple(map(lambda x: round(x, 2), sorted(np.abs(cart_direction / divP))[:-1]))

            # Extract 4-index notation if available (only when we used find_miller_indices)
            type4 = None
            type4_str = None

            result = {
                "type": milFam,
                'type1': milFamOne,
                'typeSigned': milFamSigned,
                'type4': type4,
                'type4_str': type4_str,
                'dir': rawDir,
                'eq': lineN,
                'angles': [0.0, 0.0, 0.0],
                'err': (perfect, milErrSum, 0.0, angErr),
                'structure': structure,
                'burgers_family': burgers_info['family'],
                'family_code': burgers_info['family_code']
            }

            if match_result['matched']:
                result['matched_direction'] = match_result['name']
                if match_result['family'] == '<411>':
                    # Reading this line would have had without the <411>
                    # variant templates; restored when the variant is not
                    # promoted to its parent (parent_directions.promote_variants).
                    result['legacy'] = forceAlign(line, cascade, exclude_families=('<411>',))

            return result

    else:
        # Fallback: Original algorithm for when CrystalPhysics not available
        milBasic = cart_direction / divP
        milBasicAbs = np.abs(milBasic)

        # Get lattice parameters for tolerance calculation
        if cascade:
            latticeConst = cascade.get('lat_param', 3.165)
            lattice_params = cascade.get('lattice_params', {})
        else:
            latticeConst = 3.165
            lattice_params = {}

        milErrSum = 0.0
        milErrMax = 0.0
        milMult = 1
        perfect = False

        for milMult in range(1, 3):
            curMilAbs = milBasicAbs * milMult
            milErrList = np.abs(curMilAbs - np.rint(curMilAbs))
            milErrSum = sum(milErrList)
            milErrMax = max(milErrList)

            # Calculate lattice-parameter-scaled tolerances for this Miller direction
            milErrTol, milErrTotTol = calculate_miller_tolerances(
                curMilAbs, structure, latticeConst, lattice_params
            )

            if milErrMax < (milErrTol / milMult) and milErrSum < (milErrTotTol / milMult):
                perfect = True
                break

        if not perfect:
            milErrOne = sum(np.abs(milBasicAbs - np.rint(milBasicAbs)))
            if milErrOne < milErrSum * 2:
                milMult = 1

        milFamOne = canonicalize_miller_type1(milBasic, apply_gcd=True, apply_rint=True)
        milDir = np.rint(milBasic * milMult)
        milFam = canonicalize_miller_type1(milDir, apply_gcd=True)
        milFamSigned = canonicalize_miller(milDir, apply_gcd=True)

        p1 = Point(line.r)
        pMil = Point(p1.r - milDir)

        if abs2(p1.r - pMil.r) > 0.0001:
            lineN = Line(p1, pMil)
            angErr = line.angle_to(lineN)
        else:
            lineN = line
            angErr = 0.0

        # Fallback: sorted/abs (assumes cubic structure where sign doesn't matter)
        rawDir = tuple(map(lambda x: round(x, 2), sorted(np.abs(milBasic))[:-1]))
        return {
            "type": milFam, 'type1': milFamOne, 'typeSigned': milFamSigned,
            'dir': rawDir, 'eq': lineN, 'angles': [0.0, 0.0, 0.0],
            'err': (perfect, milErrSum, milErrMax, angErr),
            'structure': structure
        }

def get_parent_table(cascade=None):
    """Variant -> parent-direction table for the current structure, or None.

    None for cubic structures, so every cubic branch is unchanged.
    """
    from .parent_directions import parent_table, has_parent_table
    if cascade is None or not has_parent_table(get_structure(cascade)):
        return None
    return parent_table(get_current_crystal_physics(cascade))


def _shared_parent_aligned(table, l1, l2, readings):
    """Lines along the shared parent through each primitive's anchor, or None.

    Only for two snapped primitives with *different* readings whose parent sets
    intersect; identical readings keep their own snapped axes.
    """
    fa1, fa2 = l1.get('forceAlign', {}), l2.get('forceAlign', {})
    r1, r2 = readings[id(l1)], readings[id(l2)]
    if r1 is None or r2 is None or r1 == r2:
        return None
    parent = table.shared_parent(r1, r2)
    if parent is None:
        return None
    u = table.unit(parent)
    out = []
    for fa in (fa1, fa2):
        r = np.asarray(fa['eq'].r, dtype=float)
        out.append({'eq': Line(Point(r), Point(r + u)), 'shared_parent': parent})
    return tuple(out)


def _parallel_hcp_pairs(lines, readings, total, result):
    """Fill angular/type matrices and index nearby parallel axes for the distance pass."""
    if len(lines) < 64 or not readings or len(set(readings.values())) != 1:
        return None
    aligned = [line['forceAlign'] for line in lines]
    if not all(a['err'][0] and a.get('structure') == 'hcp' for a in aligned):
        return None
    axis = aligned[0]['eq'].t
    if not all(np.array_equal(a['eq'].t, axis) or np.array_equal(a['eq'].t, -axis)
               for a in aligned):
        return None
    if len({a.get('burgers_family') for a in aligned}) != 1:
        return None
    # Store the dense same-family block directly in CSR. Avoid millions of
    # scalar LIL insertions and leave free-point rows/columns empty.
    n = len(lines)
    columns = np.arange(n, dtype=np.int32)
    indices = np.tile(np.arange(n-1, dtype=np.int32), (n, 1))
    indices += indices >= columns[:, None]
    ptr = np.minimum(np.arange(total+1, dtype=np.int64), n)*(n-1)
    result['adjacencyLineType'] = csr_matrix(
        (np.ones(indices.size, bool), indices.ravel(), ptr), shape=(total,total))
    # Keep the scalar angle convention (including truncation to integer).
    # Equal raw axes have zero stored angle. Their signs are immaterial.
    equations = [line['eq'] for line in lines]
    raw_axes = np.array([eq.t for eq in equations])
    for i,eq in enumerate(equations):
        if np.all(raw_axes[i+1:] == eq.t):
            continue
        angles = np.fromiter((eq.angle_to(other) for other in equations[i+1:]),float).astype(np.int8)
        nonzero = np.flatnonzero(angles)
        if len(nonzero):
            js = nonzero+i+1
            result['adjacencyAng'][i, js] = angles[nonzero]
            result['adjacencyAng'][js, i] = angles[nonzero,None]
    anchors = np.array([a['eq'].r for a in aligned])
    return axis, anchors


def cookLineAttrs(cascade, cid, clusterLines, freeIs, totalLines, low_memory=False, backend="standard"):
    """
    Create attribute matrices for a set of lines.

    Args:
        cascade: Cascade data
        cid: Cluster ID
        clusterLines: Lines in the cluster
        freeIs: Free interstitials
        totalLines: Total number of lines
        low_memory: Whether to use float16 (True) or float32 (False)
        backend: Classification backend ('standard', 'fast', 'fast2', 'gpu', 'cuda')

    Returns:
        Dictionary of attribute matrices
    """
    # Fast backend path
    if backend != "standard":
        from .classification_backends import (
            select_backend, _extract_line_arrays, _populate_sparse_matrices
        )
        backend_fn = select_backend(backend)
        if backend_fn is not None:
            arrays = _extract_line_arrays(cascade, cid, clusterLines, freeIs, totalLines)
            structure = get_structure(cascade)
            distTol = cascade['lat_param'] * get_disttol_multiplier(structure)
            pairwise = backend_fn(arrays, distTol)
            return _populate_sparse_matrices(
                pairwise, totalLines, arrays['nPoints_standard'],
                arrays['n_main'], arrays['n_free_is'], low_memory
            )

    # Standard (reference) path — original nested-loop implementation
    float_dtype = np.float16 if low_memory else np.float32
    parentTable = get_parent_table(cascade)

    res = {'nPoints': np.zeros(totalLines, dtype=np.int8),
           'nMain': 0,
           'nfreeIs': len(freeIs),
           'adjacencyDist': lil_matrix((totalLines, totalLines), dtype=float_dtype),
           'adjacencyDistParOnly': lil_matrix((totalLines, totalLines), dtype=float_dtype),
           'adjacencyDistPar': lil_matrix((totalLines, totalLines), dtype=float_dtype),
           'adjacencyAng': lil_matrix((totalLines, totalLines), dtype=np.int8),
           'adjacencyAngAligned': lil_matrix((totalLines, totalLines), dtype=np.int8),
           'adjacencyLineType': lil_matrix((totalLines, totalLines), dtype=bool)
    }
    
    from .parent_directions import line_reading
    clusterLines = [line for line in clusterLines if 'parent' not in line and 'del' not in line]
    readings = {id(line): line_reading(line['forceAlign'], parentTable) for line in clusterLines} if parentTable else {}
    parallel = _parallel_hcp_pairs(clusterLines, readings, totalLines, res)
    curI = 0
    for i, line in enumerate(clusterLines):
        
        res['nPoints'][curI] = len(line['mainPoints'])
        if line['subLine']: res['nPoints'][-1] += len(line['subLine']['points'])
        if 'isVac' in line:
            res['nMain'] += 1
        
        # Use structure-aware distance tolerance
        structure = get_structure(cascade)
        distTol = cascade['lat_param'] * get_disttol_multiplier(structure)
        if parallel is None:
            partners = range(i+1, len(clusterLines))
        else:
            axis, anchors = parallel
            # All axes are parallel, so pairs beyond the perpendicular distance
            # cutoff cannot populate any distance matrix. Recheck boundary pairs
            # using the original scalar distance below.
            offsets = anchors[i+1:]-anchors[i]
            distances = np.linalg.norm(np.cross(offsets, axis), axis=1)
            partners = np.flatnonzero(distances <= distTol+1e-10)+i+1
        for curJ in partners:
            otherLine = clusterLines[curJ]
            areTriplets = ('isVac' in line and 'isVac' in otherLine)
            areTriplets = areTriplets and ('children' not in line and 'children' not in otherLine)
            lineDist = 0.0
            lineDistPar = 0.0
            lineDistParOnly = 0.0
            cmpLine1 = line
            cmpLine2 = otherLine
            switch = False
            
            if line['forceAlign']['err'][0] and otherLine['forceAlign']['err'][0]:
                if len(line['mainPoints']) < len(otherLine['mainPoints']):
                    switch = True
            elif (line['forceAlign']['err'][0] or otherLine['forceAlign']['err'][0]):
                if line['forceAlign']['err'][0] == False:
                    switch = True
            else:
                if line['forceAlign']['err'][1] > otherLine['forceAlign']['err'][1]:
                    switch = True
            
            if switch:
                cmpLine1 = otherLine
                cmpLine2 = line
            
            cmpLine1Aligned = cmpLine1
            cmpLine2Aligned = cmpLine2
            
            if cmpLine1['forceAlign']['err'][0]: cmpLine1Aligned = cmpLine1['forceAlign']
            if cmpLine2['forceAlign']['err'][0]: cmpLine2Aligned = cmpLine2['forceAlign']

            # Variant -> parent table (HCP only; None for cubic). Two primitives
            # with different readings that share a parent translation are
            # compared about that shared parent direction.
            sharedParent = None
            if parentTable is not None:
                sharedParent = _shared_parent_aligned(parentTable, cmpLine1, cmpLine2, readings)
                if sharedParent is not None:
                    cmpLine1Aligned, cmpLine2Aligned = sharedParent

            if parallel is None:
                lineAng = line['eq'].angle_to(otherLine['eq'])
                lineAngAligned = cmpLine1Aligned['eq'].angle_to(cmpLine2Aligned['eq'])
                res['adjacencyAng'][curI,curJ] = lineAng
                res['adjacencyAngAligned'][curI,curJ] = lineAngAligned
                res['adjacencyAng'][curJ,curI] = lineAng
                res['adjacencyAngAligned'][curJ,curI] = lineAngAligned

                # Determine if lines have same crystallographic type
                # For HCP: use burgers_family (more robust) combined with angular check
                # For cubic: use type1 (3-index)
                same_type = False
                fa1 = cmpLine1['forceAlign']
                fa2 = cmpLine2['forceAlign']

                if fa1.get('structure') == 'hcp':
                    # HCP: Primary criterion is Burgers family (<a>, <c>, <c+a>)
                    # Combined with angular alignment check for robustness
                    same_family = fa1.get('burgers_family') == fa2.get('burgers_family')

                    # Lines are same type if:
                    # 1. Same Burgers family, OR
                    # 2. Nearly parallel (< 20 degrees) regardless of family assignment
                    # 3. They share a parent translation (variant -> parent table)
                    if same_family or sharedParent is not None:
                        same_type = True
                    elif lineAngAligned < 20:
                        # Parallel lines should be grouped together even if
                        # they were assigned to different <c+a> variants
                        same_type = True
                else:
                    # Cubic: Use original type1 logic
                    same_type = (fa1['type1'] == fa2['type1']) or \
                               (not(fa1['err'][0] and fa2['err'][0]) and
                                fa1['type1'] == fa2['type1'] and fa1['type1'][-1] != 0)

                if same_type:
                    res['adjacencyLineType'][curI,curJ] = True
                    res['adjacencyLineType'][curJ,curI] = True

            lineDistParOnly = cmpLine1Aligned['eq'].distance_to(cmpLine2Aligned['eq'])
            
            if areTriplets:
                p1 = Point(cascade['coords'][cascade['clusters'][cid][line['points'][1]]][:3])
                p2 = Point(cascade['coords'][cascade['clusters'][cid][otherLine['points'][1]]][:3])
                lineDist = p1.distance_to(p2)
                
                refEq = cmpLine1Aligned['eq'] if sharedParent is not None else cmpLine1['forceAlign']['eq']
                if line == cmpLine1:
                    lineDistPar = refEq.distance_to(p2)
                else:
                    lineDistPar = refEq.distance_to(p1)
            else:
                lineDist = lineDistParOnly
                lineDistPar = lineDist
            
            if lineDistParOnly > distTol:
                continue
            
            if not areTriplets:
                cmpPoints1 = cmpLine1['subLine']['points'] if cmpLine1['subLine'] else cmpLine1['mainPoints']
                cmpPoints2 = cmpLine2['subLine']['points'] if cmpLine2['subLine'] else cmpLine2['mainPoints']
                extraPoint1 = []
                extraPoint2 = []
                
                if not cmpLine1['subLine'] and 'isVac' in cmpLine1 and cmpLine1['isVac'] == 0:
                    extraPoint1 = [cmpLine1['points'][1]]
                if not cmpLine2['subLine'] and 'isVac' in cmpLine2 and cmpLine2['isVac'] == 0:
                    extraPoint2 = [cmpLine2['points'][1]]
                
                cmpLine1 = cmpLine1Aligned
                cmpLine2 = cmpLine2Aligned
                lineDist = distTol * 2
                lineDistPar = distTol * 2
                
                for x in cmpPoints1 + extraPoint1:
                    if isinstance(x, tuple): x = x[1]
                    curPoint1 = cascade['coords'][cascade['clusters'][cid][x]]
                    if curPoint1[3] == 1: continue
                    
                    for y in cmpPoints2 + extraPoint2:
                        if isinstance(y, tuple): y = y[1]
                        curPoint2 = cascade['coords'][cascade['clusters'][cid][y]]
                        if curPoint2[3] == 1: continue
                        
                        refPoint = Point(curPoint2[:3])
                        curDist = Point(curPoint1[:3]).distance_to(refPoint)
                        curDistPar = cmpLine1['eq'].distance_to(refPoint)
                        
                        if curDist < lineDist: lineDist = curDist
                        if curDistPar < lineDistPar: lineDistPar = curDistPar
                
                for x in cmpPoints2 + extraPoint2:
                    if isinstance(x, tuple): x = x[1]
                    curPoint2 = cascade['coords'][cascade['clusters'][cid][x]]
                    if curPoint2[3] == 1: continue
                    
                    for y in cmpPoints1 + extraPoint1:
                        if isinstance(y, tuple): y = y[1]
                        curPoint1 = cascade['coords'][cascade['clusters'][cid][y]]
                        if curPoint1[3] == 1: continue
                        
                        refPoint = Point(curPoint1[:3])
                        curDistPar = cmpLine2['eq'].distance_to(refPoint)
                        
                        if curDistPar < lineDistPar: lineDistPar = curDistPar
            
            if lineDistPar > distTol:
                continue
            
            if lineDist < 0.000001: lineDist = 0.02
            if lineDistPar < 0.000001: lineDistPar = 0.02
            if lineDistParOnly < 0.000001: lineDistParOnly = 0.02
            
            if lineDist < distTol:
                res['adjacencyDist'][curI,curJ] = lineDist
            
            res['adjacencyDistPar'][curI,curJ] = lineDistPar
            res['adjacencyDistParOnly'][curI,curJ] = lineDistParOnly
        
        curI += 1
    
    return res

def getTriadLines(cascade, cid, triads):
    """
    Extract lines from triad defects.
    
    Args:
        cascade: Cascade data
        cid: Cluster ID
        triads: Dictionary of triad defects
        
    Returns:
        Tuple of (lines, coordIndexMap, freeIs)
    """
    lines = []
    coordIndexMap = {}
    probablePoints = {}
    
    if cascade['cluster_sizes'][cid] < 0: return lines, coordIndexMap, probablePoints
    
    dumbbellPairSurviveIs = triads
    cvmap = {x: i for i, x in enumerate(cascade['clusters'][cid]) if cascade['coords'][x][3] == 0}
    freeIs = []
    
    for cCoordIndex, coordIndex in enumerate(cascade['clusters'][cid]):
        if coordIndex not in dumbbellPairSurviveIs:
            if cascade['coords'][coordIndex][3] == 1 and cascade['coords'][coordIndex][5] == 1:
                freeIs.append(cCoordIndex)
            continue
        
        p1 = Point(cascade['coords'][coordIndex][:3])
        p2 = Point(cascade['coords'][triads[coordIndex][1]][:3])
        line = Line(p1, p2)
        angles = getSymmetricPlaneAngle(line)
        vacIndex = triads[coordIndex][0]
        
        if vacIndex not in cvmap:
            continue
        
        vacClusterIndex = cvmap[vacIndex]
        latticeSite = Point(cascade['coords'][vacIndex][:3])
        line1 = Line(p1, latticeSite)
        line2 = Line(p2, latticeSite)
        vacAngle = abs(line1.angle_to(line2))
        includedPoints = [cCoordIndex, vacClusterIndex, cCoordIndex - 1]
        
        for pindex in includedPoints:
            coordIndexMap[pindex] = len(lines)
        
        isVac = 2
        if vacAngle < 18:
            isVac = 2
        elif vacAngle < 25:
            isVac = 1
        else:
            isVac = 0
        
        vacDist = line.distance_to(latticeSite)
        curLine = {'id': len(lines), 'eq':line, 'points':includedPoints, 'angles':angles, 'isVac': isVac, 'vacErr': (vacAngle, vacDist)}
        lines.append(curLine)
    
    return lines, coordIndexMap, freeIs

def getThreshLines(cascade, cid, startingIndex, pairs):
    """
    Extract lines from threshold pair defects.
    
    Args:
        cascade: Cascade data
        cid: Cluster ID
        startingIndex: Starting index for line IDs
        pairs: Dictionary of pair defects
        
    Returns:
        Tuple of (lines, coordIndexMap)
    """
    lines = []
    coordIndexMap = {}
    
    cluster_local_index = {gidx: lidx for lidx, gidx in enumerate(cascade['clusters'][cid])}

    for cCoordIndex, coordIndex in enumerate(cascade['clusters'][cid]):
        if cascade['coords'][coordIndex][5] == 1:
            continue
        if coordIndex not in pairs:
            continue

        otherIndex = pairs[coordIndex]
        cCoordIndex2 = cluster_local_index.get(otherIndex)
        if cCoordIndex2 is None:
            continue
        p1 = Point(cascade['coords'][coordIndex][:3])
        p2 = Point(cascade['coords'][otherIndex][:3])
        line = Line(p1, p2)
        angles = getSymmetricPlaneAngle(line)
        includedPoints = [cCoordIndex2, cCoordIndex]
        coordIndexMap[cCoordIndex] = len(lines) + startingIndex
        coordIndexMap[cCoordIndex2] = len(lines) + startingIndex
        curLine = {'id': len(lines) + startingIndex, 'eq':line, 'points':includedPoints, 'angles':angles}
        lines.append(curLine)
    
    return lines, coordIndexMap

def getExtraFreeVs(cascade, cid, coordIndexMap, coordIndexMapT):
    """
    Find extra free vacancies in a cluster.
    
    Args:
        cascade: Cascade data
        cid: Cluster ID
        coordIndexMap: Map of coordinates to line indices
        coordIndexMapT: Map of coordinates to threshold line indices
        
    Returns:
        Set of extra free vacancy indices
    """
    extraVs = set()
    
    is_vacancy_cluster = cascade['cluster_sizes'][cid] < 0

    for cCoordIndex, coordIndex in enumerate(cascade['clusters'][cid]):
        if cCoordIndex in coordIndexMap or cCoordIndex in coordIndexMapT:
            continue
        if cascade['coords'][coordIndex][3] != 0:
            continue
        if is_vacancy_cluster and cascade['coords'][coordIndex][5] != 1:
            continue
        extraVs.add(cCoordIndex)
    
    return extraVs

def addLine(line, otherLine, dist):
    """
    Add child line relationship.
    
    Args:
        line: Parent line
        otherLine: Child line
        dist: Distance between lines
    """
    if 'children' not in line:
        line['children'] = {'lines':[]}
    line['children']['lines'].append((dist, otherLine['id']))
    if 'parent' not in otherLine:
        otherLine['parent'] = []
    otherLine['parent'].append((dist, line['id']))

def addExtraV(line, neighIndex, dist):
    """
    Add extra vacancy to a line.
    
    Args:
        line: Line to add vacancy to
        neighIndex: Vacancy index
        dist: Distance to vacancy
    """
    if 'extraVs' not in line: line['extraVs'] = set()
    line['extraVs'].add(neighIndex)

def removeExtraV(line, neighIndex):
    """
    Remove extra vacancy from a line.
    
    Args:
        line: Line to remove vacancy from
        neighIndex: Vacancy index
    """
    line['extraVs'].remove(neighIndex)

def calcSize(lines, linesT):
    """
    Calculate defect counts for all lines.
    
    Args:
        lines: Main lines
        linesT: Threshold lines
    """
    for line in lines:
        if 'parent' in line: continue
        size = 1
        if 'children' in line:
            for x in line['children']['lines']:
                if x[1] < len(lines):
                    size += 1
        if 'extraVs' in line:
            line['extraVs'] = list(line['extraVs'])
            size -= len(line['extraVs'])
        line['defectCount'] = size
    
    for line in linesT:
        if 'parent' in line: continue
        size = 0
        if 'extraVs' in line:
            line['extraVs'] = list(line['extraVs'])
            size -= len(line['extraVs'])
        line['defectCount'] = size

def addForceAlignAndSort(cascade, cid, lines, linesT):
    """
    Add force alignment information and sort points.
    
    Args:
        cascade: Cascade data
        cid: Cluster ID
        lines: Main lines
        linesT: Threshold lines
    """
    sortPointsHelper = lambda a: sum(cascade['eigen_features'][cid]['coords'][a[1]])
    
    for line in lines:
        if 'parent' in line: continue
        line['mainPoints'].sort(key=sortPointsHelper)
        
        if line['subLine']:
            line['forceAlign'] = forceAlign(line['subLine']['eq'])
            line['subLine']['forceAlign'] = line['forceAlign']
            line['subLine']['points'].sort(key=sortPointsHelper)
        else:
            line['forceAlign'] = forceAlign(line['eq'])
    
    for line in linesT:
        if 'parent' in line: continue
        line['mainPoints'].sort(key=sortPointsHelper)
        line['forceAlign'] = forceAlign(line['eq'])

def findSubLine(cascade, cid, line, vacsOrig):
    """
    Find sub-line from a set of vacancies.
    
    Args:
        cascade: Cascade data
        cid: Cluster ID
        line: Parent line
        vacsOrig: Original vacancies
        
    Returns:
        Sub-line or None
    """
    vacs = list(reversed(sorted(vacsOrig)))
    mainPIndex = vacs[0][1]
    mainPReal = cascade['coords'][cascade['clusters'][cid][mainPIndex]][:3]
    otherP = vacs[1][1]
    otherPReal = cascade['coords'][cascade['clusters'][cid][otherP]][:3]
    err = vacs[0][0]
    err += vacs[1][0]
    
    if abs2(np.array(mainPReal) - np.array(otherPReal)) < 0.00001: return None
    
    subLine = Line(Point(mainPReal), Point(otherPReal))
    subLinePs = list()
    subLinePs.append((0.0, mainPIndex))
    subLinePs.append((0.0, otherP))
    
    for mainDist, index in vacs[2:]:
        curPoint = cascade['coords'][cascade['clusters'][cid][index]][:3]
        curDist = subLine.distance_to(Point(curPoint))
        
        if (curDist < mainDist):
            subLinePs.append((curDist, index))
            err += (mainDist - curDist)
    
    angles = getSymmetricPlaneAngle(subLine)
    angleErr = line['eq'].angle_to(subLine)
    
    if angleErr > 15 and len(subLinePs) <= 2:
        return None
    
    return {'eq': subLine, 'points': subLinePs, 'angles':angles, 'err': [angleErr, err]}

def addCollinearToThresh(cascade, cid, lines, coordIndexMap, linesT, coordIndexMapT, nn, extraVs, extraVsMap):
    """
    Process and add collinear defects to threshold lines.
    
    Args:
        cascade: Cascade data
        cid: Cluster ID
        lines: Main lines
        coordIndexMap: Map of coordinates to line indices
        linesT: Threshold lines
        coordIndexMapT: Map of coordinates to threshold line indices
        nn: Nearest neighbor finder
        extraVs: Extra vacancies
        extraVsMap: Map of vacancies to lines
    """
    angleTol = 18
    distTol = [0.8, cascade['lat_param']]
    
    for line in linesT:
        if 'parent' in line: continue
        pointsToLookNeighs = [cascade['eigen_features'][cid]['coords'][x] for x in line['points']]
        IgnoreNeighs = set(line['points'])
        
        while pointsToLookNeighs:
            dist, neigh = nn.radius_neighbors(pointsToLookNeighs)
            curNeigh = set()
            
            for x in neigh:
                for y in x:
                    if y in IgnoreNeighs: continue
                    if y in coordIndexMap: continue
                    curNeigh.add(y)
                    
                    if y in coordIndexMapT:
                        IgnoreNeighs.update(linesT[coordIndexMapT[y] - len(lines)]['points'])
                    else:
                        IgnoreNeighs.add(y)
            
            nextPointsToLook = []
            
            for neighIndex in curNeigh:
                neighIndex = int(neighIndex)
                
                if neighIndex in coordIndexMapT:
                    otherLine = linesT[coordIndexMapT[neighIndex]- len(lines)]
                    angleBetween = line['eq'].angle_to(otherLine['eq'])
                    dist = line['eq'].distance_to(Point(otherLine['eq'].r))
                    vacDist = Point(line['eq'].r).distance_to(Point(otherLine['eq'].r))
                    
                    if angleBetween < angleTol and dist < distTol[0] and vacDist < distTol[1]:
                        addLine(line, otherLine, vacDist)
                        nextPointsToLook.append(cascade['eigen_features'][cid]['coords'][neighIndex])
                        
                        for y in otherLine['points']:
                            coordIndexMapT[y] = line['id']
                            coordIndexMapT.pop(y)
                
                elif neighIndex in extraVs:
                    coordNeighIndex = cascade['coords'][cascade['clusters'][cid][neighIndex]][:3]
                    dist = line['eq'].distance_to(Point(coordNeighIndex))
                    
                    if neighIndex not in extraVsMap or extraVsMap[neighIndex][0] > dist:
                        if neighIndex in extraVsMap:
                            preLineIndex = extraVsMap[neighIndex][1]
                            if preLineIndex < len(lines):
                                removeExtraV(lines[preLineIndex], neighIndex)
                            else:
                                removeExtraV(linesT[preLineIndex - len(lines)], neighIndex)
                        
                        addExtraV(line, neighIndex, dist)
                        extraVsMap[neighIndex] = (dist, line['id'])
            
            pointsToLookNeighs = nextPointsToLook
        
        line['subLine'] = None
        curLinePs = list()
        curLinePs.append((0.0, line['points'][0]))
        curLinePs.append((0.0, line['points'][1]))
        
        if 'children' in line:
            for lineChIndex in line['children']['lines']:
                lineCh = linesT[lineChIndex[1] - len(lines)]
                for x in lineCh['points']:
                    curLinePs.append((lineChIndex[0], x))
        
        line['freeVs'] = list()
        line['mainPoints'] = curLinePs

'''
def addCollinearToTriadsAgain(cascade, cid, lines, coordIndexMap, linesT, coordIndexMapT):
    """
    Further process and add collinear defects to triad lines.
    
    Args:
        cascade: Cascade data
        cid: Cluster ID
        lines: Main lines
        coordIndexMap: Map of coordinates to line indices
        linesT: Threshold lines
        coordIndexMapT: Map of coordinates to threshold line indices
    """
    latConst = cascade['lat_param']
    distTolErr = 0.10
    distTol = [0.30 + distTolErr, 0.50 + distTolErr, 0.70 + (distTolErr * 2)]
    nn = NearestNeighbors(n_neighbors=5, radius=latConst * 2.0)
    tIs = []
    tIsMap = {}
    
    for line in linesT:
        if 'parent' in line: continue
        tIsMap[len(tIs)] = line['points'][1]
        tIs.append(cascade['eigen_features'][cid]['coords'][line['points'][1]])
    
    if len(tIs) == 0: return
    
    nn.fit(tIs)
    allLines = lines + linesT
    
    for line in allLines:
        if 'parent' in line or len(line['mainPoints']) < 3: continue
        if len(line['mainPoints']) <= 3 and not line['subLine']: continue
        
        pointsToLookNeighs = [cascade['eigen_features'][cid]['coords'][x[1]] for x in line['mainPoints']]
        IgnoreNeighs = set([x[1] for x in line['mainPoints']])
        
        line['oldEq'] = line['eq']
        line['eq'] = Line([Point(cascade['coords'][cascade['clusters'][cid][x[1]]][:3]) for x in line['mainPoints']])
        
        while pointsToLookNeighs:
            dist, neigh = nn.radius_neighbors(pointsToLookNeighs)
            curNeigh = set()
            
            for x in neigh:
                for y in x:
                    whatever = tIsMap[int(y)]
                    if whatever in IgnoreNeighs: continue
                    curNeigh.add(whatever)
                    IgnoreNeighs.add(whatever)
            
            nextPointsToLook = []
            
            for neighIndex in curNeigh:
                if neighIndex in coordIndexMapT:
                    otherLine = linesT[coordIndexMapT[neighIndex]- len(lines)]
                    interstitialDist = line['eq'].distance_to(Point(otherLine['eq'].r2))
                    vacDist = line['subLine']['eq'].distance_to(Point(otherLine['eq'].r)) if line['subLine'] else line['eq'].distance_to(Point(otherLine['eq'].r))
                    
                    if interstitialDist < distTol[1] and vacDist < distTol[1]:
                        nextPointsToLook.append(cascade['eigen_features'][cid]['coords'][neighIndex])
                        addLine(line, otherLine, interstitialDist)
                        cMap = coordIndexMap if line['id'] < len(lines) else coordIndexMapT
                        
                        for y in otherLine['points']:
                            cMap[y] = line['id']
                            if cMap == coordIndexMap: coordIndexMapT.pop(y)
                        
                        line['mainPoints'].append((interstitialDist, otherLine['points'][1]))
                        if line['subLine']:
                            line['subLine']['points'].append((vacDist, otherLine['points'][0]))
                        else:
                            line['mainPoints'].append((vacDist, otherLine['points'][0]))
            
            pointsToLookNeighs = nextPointsToLook
'''

def addCollinearToTriadsAgain(cascade, cid, lines, coordIndexMap, linesT, coordIndexMapT):
    latConst = cascade['lat_param']
    distTolErr = 0.10
    distTol = [0.30 + distTolErr, 0.50 + distTolErr, 0.70 + (distTolErr * 2)]#latConst * 0.3
    nn = NearestNeighbors(n_neighbors=5, radius=latConst * 2.0)
    tIs = []
    tIsMap = {}
    for line in linesT:
        if 'parent' in line: continue
        tIsMap[len(tIs)] = line['points'][1]
        tIs.append(cascade['eigen_features'][cid]['coords'][line['points'][1]])
    if len(tIs) == 0: return
    nn.fit(tIs)
    allLines = lines + linesT
    for line in allLines:
        if 'parent' in line or len(line['mainPoints']) < 3: continue
        if len(line['mainPoints']) <= 3 and not line['subLine']: continue
        pointsToLookNeighs = [cascade['eigen_features'][cid]['coords'][x[1]] for x in line['mainPoints']]
        IgnoreNeighs = set([x[1] for x in line['mainPoints']])
        #print(line['id'], IgnoreNeighs)
        line['oldEq'] = line['eq']
        line['eq'] = Line([Point(cascade['coords'][cascade['clusters'][cid][x[1]]][:3]) for x in line['mainPoints']])
        while pointsToLookNeighs:
            dist, neigh = nn.radius_neighbors(pointsToLookNeighs)
            curNeigh = set()
            for x in neigh:
                for y in x:
                    #print(y, tIsMap[int(y)])
                    whatever = tIsMap[int(y)]
                    if whatever in IgnoreNeighs: continue
                    curNeigh.add(whatever)
                    IgnoreNeighs.add(whatever)
            nextPointsToLook = []
            #if (line['id'] == 10): (curNeigh)
            for neighIndex in curNeigh:
                if neighIndex in coordIndexMapT:
                    otherLine = linesT[coordIndexMapT[neighIndex]- len(lines)]
                    #(neighIndex, line['id'])
                    interstitialDist = line['eq'].distance_to(Point(otherLine['eq'].r2))
                    vacDist = line['subLine']['eq'].distance_to(Point(otherLine['eq'].r)) if line['subLine'] else line['eq'].distance_to(Point(otherLine['eq'].r))
                    if interstitialDist < distTol[1] and vacDist < distTol[1]: # interstitial inline
                        nextPointsToLook.append(cascade['eigen_features'][cid]['coords'][neighIndex])
                        #print(line['id'], otherLine['id'])
                        addLine(line, otherLine, interstitialDist)
                        cMap = coordIndexMap if line['id'] < len(lines) else coordIndexMapT
                        for y in otherLine['points']:
                            cMap[y] = line['id']
                            if cMap == coordIndexMap: coordIndexMapT.pop(y)
                        line['mainPoints'].append((interstitialDist, otherLine['points'][1]))
                        if line['subLine']:
                            line['subLine']['points'].append((vacDist, otherLine['points'][0]))
                        else:
                            line['mainPoints'].append((vacDist, otherLine['points'][0]))
                            # add to error                                              
            pointsToLookNeighs = nextPointsToLook

    # Get structure-aware nn1_half
    nn1, _, _ = get_nn_distances(cascade)
    nn1_half = nn1 / 2.0
    
    for i, line in enumerate(allLines):
        if 'parent' in line or 'del' in line: continue
        if 'typeSigned' not in line.get('forceAlign', {}): continue
        
        for j, otherLine in enumerate(allLines[i+1:], i+1):
            if 'parent' in otherLine or 'del' in otherLine: continue
            if 'typeSigned' not in otherLine.get('forceAlign', {}): continue
            
            # Check if same signed Miller family
            # Check if same signed Miller family
            vec_a = line['forceAlign']['typeSigned']
            vec_b = otherLine['forceAlign']['typeSigned']
            
            # Check for parallel (same or opposite direction)
            # Tuple comparison works for any length (3 or 4)
            if vec_a == vec_b:
                match = True
            else:
                vec_b_neg = tuple(-x for x in vec_b)
                match = (vec_a == vec_b_neg)
                
            if match:
                # Check distance
                dist = line['forceAlign']['eq'].distance_to(otherLine['forceAlign']['eq'])
                if dist < nn1_half:
                    # Merge otherLine into line
                    addLine(line, otherLine, dist)
    return

def addCollinearToTriads(cascade, cid, lines, coordIndexMap, linesT, coordIndexMapT, extraVs):
    """
    Process and add collinear defects to triad lines.
    
    Args:
        cascade: Cascade data
        cid: Cluster ID
        lines: Main lines
        coordIndexMap: Map of coordinates to line indices
        linesT: Threshold lines
        coordIndexMapT: Map of coordinates to threshold line indices
        extraVs: Extra vacancies
        
    Returns:
        Tuple of (allFreeVs, extraVsMap)
    """
    latConst = cascade['lat_param']
    angleTol = [15, 27]
    distTolErr = 0.10
    distTol = [0.30 + distTolErr, 0.50 + distTolErr, 0.70 + (distTolErr * 2)]
    nn = NearestNeighbors(n_neighbors=5, radius=latConst * 2.0)

    nn.fit(cascade['eigen_features'][cid]['coords'])
    allFreeVs = []
    allLines = lines + linesT
    extraVsMap = {}
    
    for line in lines:
        if 'parent' in line: continue
        pointsToLookNeighs = [cascade['eigen_features'][cid]['coords'][x] for x in line['points']]
        IgnoreNeighs = set(line['points'])
        subLineVacs = [(line['vacErr'][1] + 1.0, line['points'][1])]
        isCheckSubLine = line['isVac'] != 2
        probableLines = {}
        
        while pointsToLookNeighs:
            dist, neigh = nn.radius_neighbors(pointsToLookNeighs)
            curNeigh = set()
            
            for x in neigh:
                for y in x:
                    if y in IgnoreNeighs: continue
                    curNeigh.add(y)
                    
                    if y in coordIndexMap:
                        IgnoreNeighs.update(lines[coordIndexMap[y]]['points'])
                    elif y in coordIndexMapT:
                        IgnoreNeighs.update(linesT[coordIndexMapT[y] - len(lines)]['points'])
                    else:
                        IgnoreNeighs.add(y)
            
            nextPointsToLook = []
            
            for neighIndex in curNeigh:
                neighIndex = int(neighIndex)
                
                if neighIndex in coordIndexMap:
                    otherLine = lines[coordIndexMap[neighIndex]]
                    if 'children' in otherLine: continue
                    
                    dist = lineDist(line, otherLine)
                    if (dist[0] < angleTol[0] and (dist[1] < distTol[0] or dist[2] < distTol[0])):
                        dist = dist[1] + dist[2]
                        addLine(line, otherLine, dist)
                        nextPointsToLook.append(cascade['eigen_features'][cid]['coords'][neighIndex])
                        
                        for y in otherLine['points']:
                            coordIndexMap[y] = line['id']
                        
                        if not isCheckSubLine: isCheckSubLine = otherLine['isVac'] != 2
                        subLineVacs.append((dist, otherLine['points'][1]))
                
                elif neighIndex in coordIndexMapT:
                    otherLine = linesT[coordIndexMapT[neighIndex]- len(lines)]
                    dist = lineDist(line, otherLine)
                    
                    if (dist[0] < angleTol[1] and (dist[1] < distTol[1] and dist[2] < distTol[1])):
                        totalDist = dist[1] + dist[2]
                        addLine(line, otherLine, totalDist)
                        nextPointsToLook.append(cascade['eigen_features'][cid]['coords'][neighIndex])
                        
                        for y in otherLine['points']:
                            coordIndexMap[y] = line['id']
                            coordIndexMapT.pop(y)
                        
                        subLineVacs.append((dist[0], otherLine['points'][0]))
                        if dist[0] > distTol[0]: isCheckSubLine = True
                    else:
                        interstitialDist = line['eq'].distance_to(Point(otherLine['eq'].r2))
                        
                        if interstitialDist < distTol[2]:
                            probableLines[otherLine['points'][0]] = (otherLine['id'], interstitialDist)
                            nextPointsToLook.append(cascade['eigen_features'][cid]['coords'][otherLine['points'][1]])
                            isCheckSubLine = True
                            vacDist = line['eq'].distance_to(Point(otherLine['eq'].r))
                            subLineVacs.append((vacDist, otherLine['points'][0]))
                
                elif neighIndex in extraVs:
                    coordNeighIndex = cascade['coords'][cascade['clusters'][cid][neighIndex]][:3]
                    dist = line['eq'].distance_to(Point(coordNeighIndex))
                    
                    if neighIndex not in extraVsMap or extraVsMap[neighIndex][0] > dist:
                        if neighIndex in extraVsMap: removeExtraV(lines[extraVsMap[neighIndex][1]], neighIndex)
                        addExtraV(line, neighIndex, dist)
                        extraVsMap[neighIndex] = (dist, line['id'])
            
            pointsToLookNeighs = nextPointsToLook
        
        subLinePs = set()
        freeVs = []
        
        if isCheckSubLine and len(subLineVacs) > 1:
            subLine = findSubLine(cascade, cid, line, subLineVacs)
            
            if subLine:
                for subP in subLine['points']:
                    subLinePs.add(subP[1])
                    if subP[1] not in probableLines: continue
                    otherLineI = probableLines[subP[1]]
                    addLine(line, allLines[otherLineI[0]], otherLineI[1])
                    
                    for y in allLines[otherLineI[0]]['points']:
                        coordIndexMap[y] = line['id']
                        if y in coordIndexMapT: coordIndexMapT.pop(y)
            
            line['subLine'] = subLine
        else:
            line['subLine'] = None
        
        curLinePs = list()
        curLinePs.append((0.0, line['points'][0]))
        curLinePs.append((0.0, line['points'][2]))
        
        if line['subLine'] == None or not line['points'][1] in subLinePs:
            if line['isVac'] == 0:
                freeVs.append(line['points'][1])
            else:
                curLinePs.append((line['vacErr'][1], line['points'][1]))
        
        if 'children' in line:
            for lineChIndex in line['children']['lines']:
                lineCh = allLines[lineChIndex[1]]
                
                for i, x in enumerate(lineCh['points']):
                    if line['subLine'] and x in subLinePs: continue
                    if i == 1 and 'isVac' in lineCh and lineCh['isVac'] == 0:
                        freeVs.append(x)
                        continue
                    curLinePs.append((lineChIndex[0], x))
        
        allFreeVs += freeVs
        line['freeVs'] = freeVs
        line['mainPoints'] = curLinePs
    
    addCollinearToThresh(cascade, cid, lines, coordIndexMap, linesT, coordIndexMapT, nn, extraVs, extraVsMap)
    addCollinearToTriadsAgain(cascade, cid, lines, coordIndexMap, linesT, coordIndexMapT)
    addForceAlignAndSort(cascade, cid, lines, linesT)
    calcSize(lines, linesT)
    
    return allFreeVs, extraVsMap
