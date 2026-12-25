"""
Fast backends for cookLineAttrs pairwise computation.

Each backend computes the same 6 sparse matrices as the standard nested-loop
implementation in lines_misc.cookLineAttrs, but using vectorised operations.

Backends:
  standard  – reference implementation (defers to original loop code)
  fast      – NumPy vectorized with optional Numba acceleration
  fast2     – stricter parallel-only NumPy/Numba (fastest CPU)
  gpu       – CuPy vectorized (requires CUDA)
  cuda      – CUDA kernel (requires CUDA)
"""

import numpy as np
import logging
from scipy.sparse import lil_matrix

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data extraction – shared by all fast backends
# ---------------------------------------------------------------------------

def _extract_line_arrays(cascade, cid, clusterLines, freeIs, totalLines):
    """Extract compact NumPy arrays from line objects for vectorized processing.

    Returns a dict with:
      n             – number of active lines (after filtering parent/del)
      eq_r          – (n, 3) line positions
      eq_t          – (n, 3) line directions
      fa_eq_r       – (n, 3) forceAlign line positions
      fa_eq_t       – (n, 3) forceAlign line directions
      fa_err0       – (n,) bool, forceAlign err[0]
      fa_err1       – (n,) float, forceAlign err[1]
      n_main_pts    – (n,) int, len(mainPoints)
      n_points      – (n,) int, total point count (main + sub)
      is_vac        – (n,) bool, has 'isVac'
      is_vac_val    – (n,) int, isVac value (0 if not present)
      has_children  – (n,) bool, has 'children'
      has_subline   – (n,) bool, has subLine
      is_hcp        – bool, whether structure is hcp
      burgers_family – (n,) int, encoded burgers family (0=unknown, 1=<a>, 2=<c>, 3=<c+a>)
      type1         – (n, k) int, type1 arrays (padded)
      triplet_coords – (n, 3) float, triplet point coords (NaN if not triplet-eligible)
      line_point_coords – list of (m_i, 3) arrays, coordinates for non-triplet dist calc
      line_point_coords_idx – (n, 2) int, start/end indices into flat_coords
      flat_coords   – (M, 3) float, all point coordinates flattened
      n_main        – int, count of main lines (isVac present)
      n_free_is     – int, len(freeIs)
      line_objs     – list of active line dicts (for standard backend fallback)
    """
    cluster = cascade['clusters'][cid]
    coords = cascade['coords']

    # Filter active lines
    active = []
    for line in clusterLines:
        if 'parent' not in line and 'del' not in line:
            active.append(line)

    n = len(active)
    eq_r = np.empty((n, 3), dtype=np.float64)
    eq_t = np.empty((n, 3), dtype=np.float64)
    fa_eq_r = np.empty((n, 3), dtype=np.float64)
    fa_eq_t = np.empty((n, 3), dtype=np.float64)
    fa_err0 = np.empty(n, dtype=np.bool_)
    fa_err1 = np.empty(n, dtype=np.float64)
    n_main_pts = np.empty(n, dtype=np.int32)
    n_points = np.empty(n, dtype=np.int32)  # per-line (for distance calc)
    is_vac = np.empty(n, dtype=np.bool_)
    is_vac_val = np.zeros(n, dtype=np.int32)
    has_children = np.empty(n, dtype=np.bool_)
    has_subline = np.empty(n, dtype=np.bool_)
    triplet_coords = np.full((n, 3), np.nan, dtype=np.float64)

    # nPoints_standard matches the exact standard code behavior:
    # nPoints[curI] = len(mainPoints), then nPoints[-1] += len(subLine points)
    # (subLine points accumulate into the last element of the totalLines-sized array)
    nPoints_standard = np.zeros(totalLines, dtype=np.int8)

    # Burgers family encoding
    _bf_map = {'<a>': 1, '<c>': 2, '<c+a>': 3}
    burgers_family = np.zeros(n, dtype=np.int32)

    # Type1 – collect first, then pad
    type1_list = []
    is_hcp = False
    n_main = 0

    # Point coordinates for non-triplet distance – ragged → flat
    point_coords_list = []
    point_coords_idx = np.empty((n, 2), dtype=np.int64)
    flat_offset = 0

    for idx, line in enumerate(active):
        eq = line['eq']
        eq_r[idx] = eq.r
        eq_t[idx] = eq.t

        fa = line['forceAlign']
        fa_eq_r[idx] = fa['eq'].r
        fa_eq_t[idx] = fa['eq'].t
        fa_err0[idx] = fa['err'][0]
        fa_err1[idx] = fa['err'][1]

        n_main_pts[idx] = len(line['mainPoints'])
        sub_pts = len(line['subLine']['points']) if line['subLine'] else 0
        n_points[idx] = n_main_pts[idx] + sub_pts

        # Replicate standard nPoints behavior: set [curI] = mainPoints, [-1] += subLine
        nPoints_standard[idx] = n_main_pts[idx]
        if line['subLine']:
            nPoints_standard[-1] += sub_pts

        has_vac = 'isVac' in line
        is_vac[idx] = has_vac
        if has_vac:
            is_vac_val[idx] = line['isVac']
            n_main += 1
        has_children[idx] = 'children' in line
        has_subline[idx] = bool(line['subLine'])

        if fa.get('structure') == 'hcp':
            is_hcp = True
        burgers_family[idx] = _bf_map.get(fa.get('burgers_family', ''), 0)

        t1 = fa.get('type1', ())
        type1_list.append(np.asarray(t1, dtype=np.int64) if len(t1) > 0 else np.zeros(0, dtype=np.int64))

        # Triplet coords
        if has_vac and 'children' not in line:
            pt_idx = line['points'][1]
            coord_idx = cluster[pt_idx]
            triplet_coords[idx] = coords[coord_idx][:3]

        # Point coordinates for non-triplet distance
        # Use subLine points if present, else mainPoints; plus extraPoint
        if line['subLine']:
            pts = line['subLine']['points']
        else:
            pts = line['mainPoints']

        extra = []
        if not line['subLine'] and has_vac and line['isVac'] == 0:
            extra = [line['points'][1]]

        pc = []
        for p in list(pts) + extra:
            if isinstance(p, tuple):
                p = p[1]
            c = coords[cluster[p]]
            if c[3] != 1:  # not vacancy
                pc.append(c[:3])
        if pc:
            pc_arr = np.array(pc, dtype=np.float64)
        else:
            pc_arr = np.empty((0, 3), dtype=np.float64)

        point_coords_idx[idx, 0] = flat_offset
        point_coords_idx[idx, 1] = flat_offset + len(pc_arr)
        flat_offset += len(pc_arr)
        point_coords_list.append(pc_arr)

    # Build flat coords
    if point_coords_list:
        flat_coords = np.concatenate(point_coords_list, axis=0) if flat_offset > 0 else np.empty((0, 3), dtype=np.float64)
    else:
        flat_coords = np.empty((0, 3), dtype=np.float64)

    # Pad type1 to uniform length
    if type1_list:
        max_t1 = max(len(t) for t in type1_list) if type1_list else 0
        if max_t1 == 0:
            max_t1 = 1
        type1 = np.zeros((n, max_t1), dtype=np.int64)
        for idx, t in enumerate(type1_list):
            if len(t) > 0:
                type1[idx, :len(t)] = t
    else:
        type1 = np.zeros((n, 1), dtype=np.int64)

    return {
        'n': n,
        'eq_r': eq_r,
        'eq_t': eq_t,
        'fa_eq_r': fa_eq_r,
        'fa_eq_t': fa_eq_t,
        'fa_err0': fa_err0,
        'fa_err1': fa_err1,
        'n_main_pts': n_main_pts,
        'n_points': n_points,
        'is_vac': is_vac,
        'is_vac_val': is_vac_val,
        'has_children': has_children,
        'has_subline': has_subline,
        'is_hcp': is_hcp,
        'burgers_family': burgers_family,
        'type1': type1,
        'triplet_coords': triplet_coords,
        'point_coords_idx': point_coords_idx,
        'flat_coords': flat_coords,
        'n_main': n_main,
        'n_free_is': len(freeIs),
        'nPoints_standard': nPoints_standard,
        'totalLines': totalLines,
        'line_objs': active,
    }


# ---------------------------------------------------------------------------
# Vectorized geometry helpers
# ---------------------------------------------------------------------------

def _line_line_distance_batch(r1, t1, r2, t2):
    """Vectorized line-line distance for arrays of line pairs.

    Args: r1, t1, r2, t2 each (k, 3)
    Returns: (k,) distances
    """
    d = r2 - r1  # (k, 3)
    n = np.cross(t1, t2)  # (k, 3)
    n_sq = np.sum(n * n, axis=1)  # (k,)

    # For parallel lines (n_sq ≈ 0), use cross(d, t1)
    parallel_mask = n_sq < 1e-16

    dist = np.empty(len(r1), dtype=np.float64)

    if np.any(~parallel_mask):
        dist[~parallel_mask] = np.abs(np.sum(d[~parallel_mask] * n[~parallel_mask], axis=1)) / np.sqrt(n_sq[~parallel_mask])

    if np.any(parallel_mask):
        cross_dt = np.cross(d[parallel_mask], t1[parallel_mask])
        dist[parallel_mask] = np.sqrt(np.sum(cross_dt * cross_dt, axis=1))

    return dist


def _point_line_distance_batch(points, line_r, line_t):
    """Distance from each point to a single line.

    Args:
        points: (m, 3) point coordinates
        line_r: (3,) line position
        line_t: (3,) line direction (unit)
    Returns: (m,) distances
    """
    dp = points - line_r  # (m, 3)
    proj = np.outer(np.dot(dp, line_t), line_t)  # (m, 3)
    perp = dp - proj  # (m, 3)
    return np.sqrt(np.sum(perp * perp, axis=1))


def _line_angle_batch(t1, t2):
    """Vectorized line-line angle (degrees) for arrays of direction pairs.

    Args: t1, t2 each (k, 3)
    Returns: (k,) angles in degrees
    """
    import math
    dots = np.abs(np.sum(t1 * t2, axis=1))
    np.clip(dots, 0, 1, out=dots)
    return np.degrees(np.arccos(dots))


# ---------------------------------------------------------------------------
# Fast backend (NumPy vectorized)
# ---------------------------------------------------------------------------

def cook_pairwise_fast(arrays, distTol):
    """NumPy vectorized pairwise computation.

    Returns dict with sparse-matrix-compatible data:
      adj_dist, adj_dist_par, adj_dist_par_only: lists of (i, j, val)
      adj_ang, adj_ang_aligned: lists of (i, j, val)
      adj_line_type: lists of (i, j)
    """
    n = arrays['n']
    eq_r = arrays['eq_r']
    eq_t = arrays['eq_t']
    fa_eq_r = arrays['fa_eq_r']
    fa_eq_t = arrays['fa_eq_t']
    fa_err0 = arrays['fa_err0']
    fa_err1 = arrays['fa_err1']
    n_main_pts = arrays['n_main_pts']
    is_vac = arrays['is_vac']
    has_children = arrays['has_children']
    is_hcp = arrays['is_hcp']
    burgers_family = arrays['burgers_family']
    type1 = arrays['type1']
    triplet_coords = arrays['triplet_coords']
    point_coords_idx = arrays['point_coords_idx']
    flat_coords = arrays['flat_coords']

    # Output accumulators
    adj_dist_entries = []
    adj_dist_par_entries = []
    adj_dist_par_only_entries = []
    adj_ang_entries = []
    adj_ang_aligned_entries = []
    adj_line_type_entries = []

    # Precompute per-pair: which line becomes cmpLine1 (the "reference")
    # For each pair (i, j) where j > i, determine the switch logic
    for i in range(n):
        if n - i - 1 <= 0:
            continue

        # Broadcast i against all j > i
        js = np.arange(i + 1, n)
        k = len(js)

        # --- Switch logic ---
        # Both err[0] True: switch if i has fewer mainPoints
        # One err[0] True: switch if i's err[0] is False (i.e., other has err)
        # Both err[0] False: switch if i's err[1] > j's err[1]
        both_err = fa_err0[i] & fa_err0[js]
        one_err = fa_err0[i] ^ fa_err0[js]
        neither_err = ~fa_err0[i] & ~fa_err0[js]

        switch = np.zeros(k, dtype=np.bool_)
        switch[both_err] = n_main_pts[i] < n_main_pts[js[both_err]]
        switch[one_err] = ~fa_err0[i]  # switch if i's err[0] is False
        switch[neither_err] = fa_err1[i] > fa_err1[js[neither_err]]

        # cmp1_idx, cmp2_idx: which line is "reference" vs "other"
        cmp1_idx = np.where(switch, js, np.full(k, i, dtype=np.int64))
        cmp2_idx = np.where(switch, np.full(k, i, dtype=np.int64), js)

        # --- Aligned line data ---
        # cmpLine1Aligned = cmpLine1['forceAlign'] if err[0] else cmpLine1
        # For aligned: use fa_eq if err[0], else eq
        c1_use_fa = fa_err0[cmp1_idx]
        c2_use_fa = fa_err0[cmp2_idx]

        c1_r = np.where(c1_use_fa[:, None], fa_eq_r[cmp1_idx], eq_r[cmp1_idx])
        c1_t = np.where(c1_use_fa[:, None], fa_eq_t[cmp1_idx], eq_t[cmp1_idx])
        c2_r = np.where(c2_use_fa[:, None], fa_eq_r[cmp2_idx], eq_r[cmp2_idx])
        c2_t = np.where(c2_use_fa[:, None], fa_eq_t[cmp2_idx], eq_t[cmp2_idx])

        # --- Angles ---
        lineAng = _line_angle_batch(
            np.broadcast_to(eq_t[i], (k, 3)),
            eq_t[js]
        )
        lineAngAligned = _line_angle_batch(c1_t, c2_t)

        # Store angles (symmetric)
        for p, j_val in enumerate(js):
            adj_ang_entries.append((i, j_val, int(lineAng[p])))
            adj_ang_entries.append((j_val, i, int(lineAng[p])))
            adj_ang_aligned_entries.append((i, j_val, int(lineAngAligned[p])))
            adj_ang_aligned_entries.append((j_val, i, int(lineAngAligned[p])))

        # --- Same type ---
        if is_hcp:
            same_family = burgers_family[cmp1_idx] == burgers_family[cmp2_idx]
            same_type = same_family | (lineAngAligned < 20)
        else:
            t1_arr = type1[cmp1_idx]
            t2_arr = type1[cmp2_idx]
            type_eq = np.all(t1_arr == t2_arr, axis=1)
            both_not_err = ~(fa_err0[cmp1_idx] & fa_err0[cmp2_idx])
            last_nonzero = t1_arr[:, -1] != 0 if t1_arr.shape[1] > 0 else np.zeros(k, dtype=np.bool_)
            same_type = type_eq | (both_not_err & type_eq & last_nonzero)

        for p, j_val in enumerate(js):
            if same_type[p]:
                adj_line_type_entries.append((i, j_val))
                adj_line_type_entries.append((j_val, i))

        # --- Distance: lineDistParOnly (aligned line-line) ---
        lineDistParOnly = _line_line_distance_batch(c1_r, c1_t, c2_r, c2_t)

        # Early exit: skip pairs where lineDistParOnly > distTol
        valid_mask = lineDistParOnly <= distTol

        # --- Triplet check ---
        are_triplets = is_vac[i] & is_vac[js] & ~has_children[i] & ~has_children[js]

        # Process each valid pair
        for p in np.where(valid_mask)[0]:
            j_val = js[p]
            ldpo = lineDistParOnly[p]
            is_trip = are_triplets[p]

            if is_trip:
                # Triplet: point-point distance
                tc_i = triplet_coords[i]
                tc_j = triplet_coords[j_val]
                lineDist = np.sqrt(np.sum((tc_i - tc_j) ** 2))

                # lineDistPar: distance from cmpLine1's forceAlign line to one of the points
                if not switch[p]:
                    # line i is cmpLine1
                    pt = tc_j
                    lr = fa_eq_r[i]
                    lt = fa_eq_t[i]
                else:
                    pt = tc_i
                    lr = fa_eq_r[j_val]
                    lt = fa_eq_t[j_val]
                dp = pt - lr
                proj = np.dot(dp, lt) * lt
                lineDistPar = np.sqrt(np.sum((dp - proj) ** 2))
            else:
                # Non-triplet: min point-point and point-line distances
                s1, e1 = point_coords_idx[cmp1_idx[p]]
                s2, e2 = point_coords_idx[cmp2_idx[p]]
                pts1 = flat_coords[s1:e1]
                pts2 = flat_coords[s2:e2]

                if len(pts1) == 0 or len(pts2) == 0:
                    continue

                # Min point-point distance
                # Use broadcasting: (m1, 1, 3) - (1, m2, 3) → (m1, m2, 3)
                diffs = pts1[:, None, :] - pts2[None, :, :]
                pw_dists = np.sqrt(np.sum(diffs * diffs, axis=2))
                lineDist = pw_dists.min()

                # Min point-line distance (pts1 to line c1, pts2 to line c2)
                # Forward: pts2 projected onto c1's line
                lr1, lt1 = c1_r[p], c1_t[p]
                lr2, lt2 = c2_r[p], c2_t[p]

                dp2 = pts2 - lr1
                proj2 = np.outer(np.dot(dp2, lt1), lt1)
                perp2 = dp2 - proj2
                d_pts2_to_line1 = np.sqrt(np.sum(perp2 * perp2, axis=1))

                dp1 = pts1 - lr2
                proj1 = np.outer(np.dot(dp1, lt2), lt2)
                perp1 = dp1 - proj1
                d_pts1_to_line2 = np.sqrt(np.sum(perp1 * perp1, axis=1))

                lineDistPar = min(d_pts2_to_line1.min(), d_pts1_to_line2.min())

            if lineDistPar > distTol:
                continue

            # Clamp tiny values
            if lineDist < 0.000001:
                lineDist = 0.02
            if lineDistPar < 0.000001:
                lineDistPar = 0.02
            if ldpo < 0.000001:
                ldpo = 0.02

            if lineDist < distTol:
                adj_dist_entries.append((i, j_val, lineDist))
            adj_dist_par_entries.append((i, j_val, lineDistPar))
            adj_dist_par_only_entries.append((i, j_val, ldpo))

    return {
        'adj_dist': adj_dist_entries,
        'adj_dist_par': adj_dist_par_entries,
        'adj_dist_par_only': adj_dist_par_only_entries,
        'adj_ang': adj_ang_entries,
        'adj_ang_aligned': adj_ang_aligned_entries,
        'adj_line_type': adj_line_type_entries,
    }


def cook_pairwise_fast2(arrays, distTol):
    """Stricter parallel-only path — same logic as fast but with Numba inner loops."""
    try:
        from .classification_numba import cook_pairwise_numba
        return cook_pairwise_numba(arrays, distTol)
    except ImportError:
        logger.info("Numba not available for fast2 classification backend, falling back to fast")
        return cook_pairwise_fast(arrays, distTol)


def cook_pairwise_gpu(arrays, distTol):
    """CuPy-based pairwise computation."""
    try:
        import cupy as cp
    except ImportError:
        logger.info("CuPy not available for gpu classification backend, falling back to fast")
        return cook_pairwise_fast(arrays, distTol)
    # GPU implementation – delegate to fast for now, placeholder for future
    logger.info("GPU classification backend not yet optimized, using fast backend")
    return cook_pairwise_fast(arrays, distTol)


def cook_pairwise_cuda(arrays, distTol):
    """CUDA kernel pairwise computation."""
    logger.info("CUDA classification backend not yet optimized, using fast backend")
    return cook_pairwise_fast(arrays, distTol)


# ---------------------------------------------------------------------------
# Sparse matrix population (shared post-processing)
# ---------------------------------------------------------------------------

def _populate_sparse_matrices(pairwise_result, totalLines, nPoints_standard, n_main, n_free_is, low_memory=False):
    """Convert pairwise result into the same dict format as cookLineAttrs returns."""
    float_dtype = np.float16 if low_memory else np.float32

    res = {
        'nPoints': nPoints_standard,
        'nMain': n_main,
        'nfreeIs': n_free_is,
        'adjacencyDist': lil_matrix((totalLines, totalLines), dtype=float_dtype),
        'adjacencyDistParOnly': lil_matrix((totalLines, totalLines), dtype=float_dtype),
        'adjacencyDistPar': lil_matrix((totalLines, totalLines), dtype=float_dtype),
        'adjacencyAng': lil_matrix((totalLines, totalLines), dtype=np.int8),
        'adjacencyAngAligned': lil_matrix((totalLines, totalLines), dtype=np.int8),
        'adjacencyLineType': lil_matrix((totalLines, totalLines), dtype=bool),
    }

    for i, j, v in pairwise_result['adj_dist']:
        res['adjacencyDist'][i, j] = float_dtype(v)

    for i, j, v in pairwise_result['adj_dist_par']:
        res['adjacencyDistPar'][i, j] = float_dtype(v)

    for i, j, v in pairwise_result['adj_dist_par_only']:
        res['adjacencyDistParOnly'][i, j] = float_dtype(v)

    for i, j, v in pairwise_result['adj_ang']:
        res['adjacencyAng'][i, j] = v

    for i, j, v in pairwise_result['adj_ang_aligned']:
        res['adjacencyAngAligned'][i, j] = v

    for i, j in pairwise_result['adj_line_type']:
        res['adjacencyLineType'][i, j] = True

    return res


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------

_BACKENDS = {
    'fast': cook_pairwise_fast,
    'fast2': cook_pairwise_fast2,
    'gpu': cook_pairwise_gpu,
    'cuda': cook_pairwise_cuda,
}

_FALLBACK_CHAIN = ('fast2', 'fast')


def select_backend(requested):
    """Select the backend function. Returns None for 'standard'."""
    if requested == 'standard':
        return None
    if requested in _BACKENDS:
        return _BACKENDS[requested]
    logger.warning(f"Unknown classification backend '{requested}', falling back to standard")
    return None
