"""
Optimized implementations for performance-critical functions.

This module provides accelerated versions of computationally intensive
algorithms using numba, cupy, and CUDA when available.
"""
import numpy as np
import math

from .config import HAS_NUMBA, HAS_CUPY, HAS_CUDA

# Import conditionally based on available libraries
if HAS_NUMBA:
    from numba import njit, prange, cuda

if HAS_CUPY:
    import cupy as cp

#############################################################################
# Numba-accelerated CPU implementations
#############################################################################

if HAS_NUMBA:
    @njit(parallel=True)
    def getDists1_numba_cpu(allLines, allLinesB, boxSize, nn1):
        """
        Numba-accelerated distance calculation between lines.
        
        Args:
            allLines: Array of line types
            allLinesB: Array of line directions and positions
            boxSize: Size of simulation box
            nn1: Distance threshold
            
        Returns:
            Boolean matrix of nearby lines
        """
        n = len(allLines)
        dists = np.zeros((len(allLines), len(allLines)), dtype=np.bool_)
        nn1Sqr = nn1*nn1
        boxSqr = (boxSize)**2
        halfBoxSqr = (boxSize / 2.0)**2
        
        for i in prange(len(allLines)):
            for j in range(i+1, len(allLines)):
                if (allLines[i] != allLines[j]): continue
                angle = 57.29577*np.arccos(min(1, abs(np.dot(allLinesB[i][0], allLinesB[j][0]))))
                if angle > 27: continue
                d = allLinesB[j][1] - allLinesB[i][1]
                n = np.cross(allLinesB[i][0], allLinesB[j][0])
                sumn = sum(n**2)
                if sumn < 1e-6:
                    distSqr = sum(np.cross(d,allLinesB[i][0])**2)
                    if distSqr > halfBoxSqr: distSqr = boxSqr - distSqr
                else:
                    distSqr = np.dot(d, n)**2/sumn
                    if distSqr > halfBoxSqr: distSqr = boxSqr - distSqr
                dists[i,j] = (distSqr < nn1Sqr)
        
        return dists
    
    @njit(parallel=True)
    def getDists2_numba_cpu(allLines, allLinesB, boxSize, nn1):
        """
        Numba-accelerated distance calculation for strictly parallel lines.
        
        Args:
            allLines: Array of line types
            allLinesB: Array of line directions and positions
            boxSize: Size of simulation box
            nn1: Distance threshold
            
        Returns:
            Boolean matrix of nearby lines
        """
        n = len(allLines)
        dists = np.zeros((len(allLines), len(allLines)), dtype=np.bool_)
        nn1Sqr = nn1*nn1
        boxSqr = (boxSize)**2
        halfBoxSqr = (boxSize / 2.0)**2
        
        for i in prange(len(allLines)):
            for j in range(i+1, len(allLines)):
                if (allLines[i] != allLines[j]): continue
                n = np.cross(allLinesB[i][0], allLinesB[j][0])
                if sum(n**2) > 1e-16: continue
                d = allLinesB[j][1] - allLinesB[i][1]
                distSqr = sum(np.cross(d,allLinesB[i][0])**2)
                if distSqr > halfBoxSqr: distSqr = boxSqr - distSqr
                dists[i,j] = (distSqr < nn1Sqr)
        
        return dists

#############################################################################
# Vectorized CPU implementations
#############################################################################

def getDists1_numba_vectorized(allLinesTypes, allLinesR, allLinesT, boxSize, nn1):
    """
    Vectorized distance calculation between lines.
    
    Args:
        allLinesTypes: Array of line types
        allLinesR: Array of line positions
        allLinesT: Array of line directions
        boxSize: Size of simulation box
        nn1: Distance threshold
        
    Returns:
        Boolean matrix of nearby lines
    """
    n = len(allLinesTypes)
    nn1Sqr = nn1 * nn1
    boxSqr = boxSize**2
    halfBoxSqr = (boxSize / 2.0)**2
    rad_to_deg = 57.29577  # Conversion factor from radians to degrees

    # Create masks for pairs of lines with the same type and in the upper triangle
    type_mask = (allLinesTypes[:, None] == allLinesTypes[None, :])
    triu_mask = np.triu(np.ones((n, n), dtype=np.bool_), 1)

    # Compute angles using broadcastng
    dot_products = np.dot(allLinesT, allLinesT.T)
    angles = rad_to_deg * np.arccos(np.clip(np.abs(dot_products), -1.0, 1.0))
    angle_mask = (angles <= 27)

    # Compute distance vectors using broadcasting
    d_vectors = allLinesR[:, None, :] - allLinesR[None, :, :]  # Shape (n, n, 3)

    cross_products_non_parallel = np.cross(allLinesT[:, None, :], allLinesT[None, :, :])
    n_norms = np.sum(cross_products_non_parallel**2, axis=-1)

    # Parallel and nearly parallel cases
    parallel_mask = n_norms < 1e-6
    non_parallel_mask = ~parallel_mask

    # Case 1: Parallel lines (angle < 1e-6)
    cross_products_parallel = np.cross(d_vectors, allLinesT[:, None, :])
    distSqr_parallel = np.sum(cross_products_parallel**2, axis=-1)
    distSqr_parallel = np.where(distSqr_parallel > halfBoxSqr, boxSqr - distSqr_parallel, distSqr_parallel)

    # Case 2: Non-parallel lines
    distSqr_non_parallel = np.sum(d_vectors * cross_products_non_parallel, axis=-1)**2 / np.maximum(n_norms, 1e-10)
    distSqr_non_parallel = np.where(distSqr_non_parallel > halfBoxSqr, boxSqr - distSqr_non_parallel, distSqr_non_parallel)

    # Combine results based on parallel/non-parallel cases
    distSqr = np.where(parallel_mask, distSqr_parallel, distSqr_non_parallel)

    # Final mask: lines must be of the same type, within the angle tolerance, and distance below threshold
    final_mask = type_mask & triu_mask & angle_mask & (distSqr < nn1Sqr)

    return final_mask

def getDists2_numba_vectorized(allLinesTypes, allLinesR, allLinesT, boxSize, nn1):
    """
    Vectorized calculation for distances between strictly parallel lines.
    
    Args:
        allLinesTypes: Array of line types
        allLinesR: Array of line positions
        allLinesT: Array of line directions
        boxSize: Size of simulation box
        nn1: Distance threshold
        
    Returns:
        Boolean matrix of nearby lines
    """
    n = len(allLinesTypes)
    nn1Sqr = nn1 * nn1
    boxSqr = boxSize**2
    halfBoxSqr = (boxSize / 2.0)**2

    # Create masks for pairs of lines with the same type and in the upper triangle
    type_mask = (allLinesTypes[:, None] == allLinesTypes[None, :])
    triu_mask = np.triu(np.ones((n, n), dtype=np.bool_), 1)

    # Compute n_norms (square of the magnitude of the cross product of direction vectors)
    # For parallel lines, the cross product (and thus n_norms) should be close to zero.
    cross_products_directions = np.cross(allLinesT[:, None, :], allLinesT[None, :, :])
    n_norms = np.sum(cross_products_directions**2, axis=-1)

    # Strict parallel mask based on n_norms (cross product square magnitude)
    strict_parallel_mask = (n_norms < 1e-16)

    # Compute distance vectors between reference points of the lines
    d_vectors = allLinesR[:, None, :] - allLinesR[None, :, :]  # Shape (n, n, 3)

    # Calculate distance squared for parallel lines: sum(cross(d_vectors, line_direction_vector)**2)
    cross_products_dist_calc = np.cross(d_vectors, allLinesT[:, None, :])
    distSqr = np.sum(cross_products_dist_calc**2, axis=-1)

    # Apply periodic boundary conditions
    distSqr = np.where(distSqr > halfBoxSqr, boxSqr - distSqr, distSqr)

    # Final mask: lines must be of the same type, in the upper triangle,
    # satisfy the strict parallel condition, and have distance below threshold
    final_mask = type_mask & triu_mask & strict_parallel_mask & (distSqr < nn1Sqr)

    return final_mask


#############################################################################
# KD-tree implementation (sub-quadratic, sparse)
#############################################################################

def getDists_kdtree(allLinesTypes, allLinesR, allLinesT, box, nn1,
                    site_coords, site_line_idx, query_mult=2.0):
    """Sparse parallel-line adjacency via a KD-tree spatial pre-filter.

    Same connection semantics as ``getDists2_numba_vectorized`` — link two lines
    that share a type/family, are strictly parallel, and whose perpendicular
    line-to-line distance is below ``nn1`` — but the test is evaluated only for
    the O(n) *spatially adjacent* candidate pairs found by a KD-tree over the
    lines' lattice sites, instead of the dense O(n²) all-pairs grid. This is
    O(n log n) time and O(n) memory: no (n, n, 3) intermediates are ever formed.

    Distant collinear line pairs (which the dense backends link but
    ``_split_lines_by_contiguity`` then separates) are simply never linked here,
    so the resulting loops match the dense path's post-split result.

    Parameters
    ----------
    allLinesTypes : (n,) int      per-line family/type code
    allLinesR     : (n, 3) float  line reference point
    allLinesT     : (n, 3) float  line unit direction
    box           : (3,) float    periodic box lengths (<=0 on an axis disables PBC)
    nn1           : float         perpendicular-distance threshold (a.k.a. dist_thresh)
    site_coords   : (m, 3) float  every line's lattice sites, stacked
    site_line_idx : (m,) int      index of the line that owns each site
    query_mult    : float         site-proximity query radius = query_mult * nn1

    Returns
    -------
    scipy.sparse.csr_matrix (n, n) bool, upper-triangular adjacency.
    """
    from scipy.spatial import KDTree
    from scipy.sparse import csr_matrix, coo_matrix

    n = int(len(allLinesTypes))
    empty = csr_matrix((n, n), dtype=bool)
    if n < 2 or site_coords is None or len(site_coords) == 0:
        return empty

    box = np.asarray(box, dtype=float).ravel()
    use_pbc = box.size >= 3 and np.all(box[:3] > 0)
    site_coords = np.ascontiguousarray(site_coords, dtype=float)
    site_line_idx = np.asarray(site_line_idx)

    # 1) KD-tree candidate line pairs from lattice-site proximity — O(m log m).
    r_query = float(query_mult * nn1)
    try:
        if use_pbc:
            tree = KDTree(np.mod(site_coords, box[:3]), boxsize=box[:3])
        else:
            tree = KDTree(site_coords)
        site_pairs = tree.query_pairs(r_query, output_type='ndarray')
    except Exception:
        # Degrade safely: caller can compare against a dense backend.
        return empty
    if len(site_pairs) == 0:
        return empty

    li = site_line_idx[site_pairs[:, 0]]
    lj = site_line_idx[site_pairs[:, 1]]
    keep = li != lj
    li, lj = li[keep], lj[keep]
    if len(li) == 0:
        return empty
    # Upper-triangle + dedupe the candidate line pairs.
    lo = np.minimum(li, lj)
    hi = np.maximum(li, lj)
    cand = np.unique(lo.astype(np.int64) * n + hi.astype(np.int64))
    a = (cand // n).astype(np.intp)
    b = (cand % n).astype(np.intp)

    # 2) Exact getDists2 test on candidates only — vectorized over O(n) pairs.
    same_type = allLinesTypes[a] == allLinesTypes[b]
    ta = allLinesT[a]
    tb = allLinesT[b]
    parallel = np.sum(np.cross(ta, tb) ** 2, axis=1) < 1e-16
    d = allLinesR[a] - allLinesR[b]
    if use_pbc:
        d = d - box[:3] * np.round(d / box[:3])  # minimum-image
    perp2 = np.sum(np.cross(d, ta) ** 2, axis=1)
    within = perp2 < (nn1 * nn1)

    good = same_type & parallel & within
    if not np.any(good):
        return empty
    a = a[good]
    b = b[good]
    return coo_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(n, n)).tocsr()


#############################################################################
# GPU implementations with CuPy
#############################################################################

def getDists_cupy_vectorized(allLinesTypes, allLinesR, allLinesT, boxSize, nn1):
    """
    CuPy-based vectorized implementation for distance calculation.
    
    Args:
        allLinesTypes: Array of line types
        allLinesR: Array of line positions
        allLinesT: Array of line directions
        boxSize: Size of simulation box
        nn1: Distance threshold
        
    Returns:
        Boolean matrix of nearby lines
    """
    if not HAS_CUPY:
        return getDists1_numba_vectorized(allLinesTypes, allLinesR, allLinesT, boxSize, nn1)
    
    n = len(allLinesTypes)
    nn1Sqr = nn1 * nn1
    boxSqr = boxSize**2
    halfBoxSqr = (boxSize / 2.0)**2
    rad_to_deg = 57.29577  # Conversion factor from radians to degrees

    # Convert to CuPy arrays
    allLinesTypes = cp.array(allLinesTypes)
    allLinesR = cp.array(allLinesR)
    allLinesT = cp.array(allLinesT)

    # Create masks for pairs of lines with the same type
    type_mask = (allLinesTypes[:, None] == allLinesTypes[None, :])
    triu_mask = cp.triu(cp.ones((n, n), dtype=cp.bool_), 1)

    # Compute angles using broadcasting
    dot_products = cp.dot(allLinesT, allLinesT.T)
    angles = rad_to_deg * cp.arccos(cp.clip(cp.abs(dot_products), -1.0, 1.0))
    angle_mask = (angles <= 27)

    # Compute distance vectors using broadcasting
    d_vectors = allLinesR[:, None, :] - allLinesR[None, :, :]  # Shape (n, n, 3)

    # Compute cross products
    cross_products = cp.cross(allLinesT[:, None, :], allLinesT[None, :, :])
    n_norms = cp.sum(cross_products**2, axis=-1)
    
    # Parallel and nearly parallel cases
    parallel_mask = n_norms < 1e-6
    
    # Case 1: Parallel lines
    cross_products_parallel = cp.cross(d_vectors, allLinesT[:, None, :])
    distSqr_parallel = cp.sum(cross_products_parallel**2, axis=-1)
    distSqr_parallel = cp.where(distSqr_parallel > halfBoxSqr, boxSqr - distSqr_parallel, distSqr_parallel)
    
    # Case 2: Non-parallel lines
    dot_cross = cp.sum(d_vectors * cross_products, axis=-1)
    distSqr_non_parallel = dot_cross**2 / cp.maximum(n_norms, 1e-10)
    distSqr_non_parallel = cp.where(distSqr_non_parallel > halfBoxSqr, boxSqr - distSqr_non_parallel, distSqr_non_parallel)
    
    # Combine results
    distSqr = cp.where(parallel_mask, distSqr_parallel, distSqr_non_parallel)
    
    # Final mask
    final_mask = type_mask & triu_mask & angle_mask & (distSqr < nn1Sqr)
    
    # Convert result back to numpy
    return final_mask.get() if HAS_CUPY else final_mask

#############################################################################
# CUDA kernel implementations
#############################################################################

if HAS_CUDA:
    @cuda.jit
    def compute_dists_kernel(dists, allLinesTypes, allLinesR, allLinesT, boxSize, nn1):
        """
        CUDA kernel for distance calculation.
        
        Args:
            dists: Output distance matrix
            allLinesTypes: Array of line types
            allLinesR: Array of line positions
            allLinesT: Array of line directions
            boxSize: Size of simulation box
            nn1: Distance threshold
        """
        i, j = cuda.grid(2)
        
        n = allLinesR.shape[0]
        
        if i >= n or j >= n or i >= j:
            return
        
        # Skip if different types
        if allLinesTypes[i] != allLinesTypes[j]:
            return
        
        # Calculate angle
        t_i = allLinesT[i]
        t_j = allLinesT[j]
        dot = t_i[0] * t_j[0] + t_i[1] * t_j[1] + t_i[2] * t_j[2]
        clipped_dot = max(-1.0, min(1.0, abs(dot)))
        angle = math.acos(clipped_dot) * 57.29577  # radians to degrees
        
        if angle > 27.0:
            return
        
        # Calculate cross product
        cross_x = t_i[1] * t_j[2] - t_i[2] * t_j[1]
        cross_y = t_i[2] * t_j[0] - t_i[0] * t_j[2]
        cross_z = t_i[0] * t_j[1] - t_i[1] * t_j[0]
        cross_norm_sq = cross_x**2 + cross_y**2 + cross_z**2
        
        # Calculate displacement vector
        d_x = allLinesR[j][0] - allLinesR[i][0]
        d_y = allLinesR[j][1] - allLinesR[i][1]
        d_z = allLinesR[j][2] - allLinesR[i][2]
        
        # Calculate distance
        nn1Sqr = nn1 * nn1
        halfBoxSqr = (boxSize / 2.0)**2
        boxSqr = boxSize**2
        
        distSqr = 0.0
        if cross_norm_sq < 1e-6:  # Parallel case
            # Cross product d × t_i
            d_cross_x = d_y * t_i[2] - d_z * t_i[1]
            d_cross_y = d_z * t_i[0] - d_x * t_i[2]
            d_cross_z = d_x * t_i[1] - d_y * t_i[0]
            distSqr = d_cross_x**2 + d_cross_y**2 + d_cross_z**2
        else:  # Non-parallel case
            numerator = d_x * cross_x + d_y * cross_y + d_z * cross_z
            distSqr = (numerator**2) / cross_norm_sq
        
        # Apply periodic boundary conditions
        if distSqr > halfBoxSqr:
            distSqr = boxSqr - distSqr
            
        dists[i, j] = (distSqr < nn1Sqr)

def getDists_cuda(allLinesTypes, allLinesR, allLinesT, boxSize, nn1):
    """
    Full CUDA implementation for distance calculation.
    
    Args:
        allLinesTypes: Array of line types
        allLinesR: Array of line positions
        allLinesT: Array of line directions
        boxSize: Size of simulation box
        nn1: Distance threshold
        
    Returns:
        Boolean matrix of nearby lines
    """
    if not HAS_CUDA:
        return getDists_cupy_vectorized(allLinesTypes, allLinesR, allLinesT, boxSize, nn1)
    
    n = len(allLinesTypes)
    
    # Prepare data
    allLinesTypes = np.array(allLinesTypes, dtype=np.int32)
    allLinesR = np.array(allLinesR, dtype=np.float32)
    allLinesT = np.array(allLinesT, dtype=np.float32)
    dists = np.zeros((n, n), dtype=np.bool_)
    
    # Allocate memory on the GPU
    d_allLinesTypes = cuda.to_device(allLinesTypes)
    d_allLinesR = cuda.to_device(allLinesR)
    d_allLinesT = cuda.to_device(allLinesT)
    d_dists = cuda.to_device(dists)
    
    # Define grid and block dimensions
    threads_per_block = (16, 16)
    blocks_per_grid_x = (n + threads_per_block[0] - 1) // threads_per_block[0]
    blocks_per_grid_y = (n + threads_per_block[1] - 1) // threads_per_block[1]
    blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y)
    
    # Launch the kernel
    compute_dists_kernel[blocks_per_grid, threads_per_block](
        d_dists, d_allLinesTypes, d_allLinesR, d_allLinesT, boxSize, nn1
    )
    
    # Copy result back to the host
    dists = d_dists.copy_to_host()
    
    return dists