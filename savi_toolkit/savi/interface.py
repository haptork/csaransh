"""
Main processor module for SaVi dislocation analysis.

This module provides functions for processing cascades and extracting 
dislocation information using different strategies.
"""
import numpy as np
import logging

from itertools import compress
from scipy.sparse.csgraph import connected_components
from scipy.sparse import lil_matrix, coo_matrix

from .config import MAX_LINES, DEFAULT_METHOD, AUTO_CROSSOVER_N, orientName
from .crystal_constants import get_nn_distances, get_structure, get_surface_neigh_limit
from .geo import Point, Line, Plane
from .lines_misc import (
    cookLineAttrs,
    set_crystal_physics,
    get_parent_table,
)
from .samuh import (
    findComponents, findDislocationDirection, findComponentClass, store_cluster_labels,
    parent_resultant_for_lines,
)
from .utils import (
    alpha_shape, compute_polygon_area, project_onto_plane, getTotalLines, makeSerializable, linesSizes, inflate_loop_curve
)
from .visualization import plotDefectLoop, plotDefectLoopLines, plot_segment_character_analysis
from .optimizations import (
    getDists1_numba_vectorized, getDists2_numba_vectorized, getDists_cupy_vectorized, getDists_cuda,
    getDists_kdtree
)
from .venuFeat import getLineFeat, lineFeatsForCluster, getPointDefectLines
from .stage_cache import get_line_data, set_line_data, get_or_build_lattice_groups

import alphashape # For concave hull
from shapely.geometry import Polygon, MultiPolygon # To check the type of result from alphashape
# You might also need KDTree for mapping points if alphashape doesn't return indices
from scipy.spatial import KDTree
import math
import matplotlib.pyplot as plt

# Add the habit plane analysis functions
from .habit_plane import (
    analyze_loop_with_habit_plane,
)
from .burgers_magnitude import infer_burgers
from .contour_geometry import (stable_alpha_shape, contour_consistency, geometric_boundary_mask, component_alpha_shape,
                               enclosed_area, row_closed_contour)

logger = logging.getLogger(__name__)

MIN_SIZE_FOR_LOOP = 4

# A genuine loop is one spatially-connected ring of defects. The line-to-line
# grouping (`Line.distance_to < nn1`) measures distance between line *equations*
# and so ignores separation ALONG the line axis — collinear triads that are far
# apart along their direction can be merged into one component, producing a
# spurious "loop" whose vertices are actually 2+ separated clusters (its Burgers
# vector then just reflects the inter-cluster direction and its habit plane is a
# garbage fit).
#
# The fix is a lattice-site nearest-distance criterion (per user's scheme): two
# lines belong to the same loop only if the nearest distance between their actual
# lattice sites is below a threshold — collinear triads separated by a large empty
# gap fail this even though their line *equations* nearly coincide. Realised as a
# single-linkage split of a component's lines: all lattice sites are joined when
# within LOOP_CONTIGUITY_NN_MULT × nn1 (PBC-aware) and lines are grouped by the
# connected sub-cluster their sites fall in. Single-linkage over the sites gives
# exactly the same components as edge = (min inter-site distance < threshold)
# between line pairs, but in O(N log N) via a KD-tree instead of O(n²) pairwise.
LOOP_CONTIGUITY_NN_MULT = 3.0
# Two-means split of member heights counts as two sheets only above this
# separation / pooled sd (a single Gaussian sheet gives ~2.7).
TWO_SHEET_FISHER = 3.0
# HCP interstitial loops: weight of each surviving interstitial in the habit-plane fit, beside the one
# lattice-site centroid per boundary line (weight 0.5 to 1.5). The extra atoms are where the loop is;
# the sites are the tails of their strings.
HCP_SURVIVOR_WEIGHT = 3.0
# HCP interstitial loops: a surviving interstitial outside the cluster joins the contour when it lies in the
# loop's sheet next to it. Reach (to a member or an already adopted atom) in units of a; height above the
# contour plane in units of c. Inside sheet clusters 9 in 10 surviving atoms have a neighbour within 1.4 a
# and all within 2.4 a; beyond 2 a the outside atoms are no more often in the sheet than chance.
HCP_ADOPT_REACH_A = 2.0
HCP_ADOPT_HEIGHT_C = 0.5
# Atoms of clusters up to this net size, of either sign, may be adopted (as may free atoms). A larger cluster,
# interstitial or vacancy, keeps its atoms.
HCP_ADOPT_MAX_CLUSTER = 6
# An HCP interstitial cluster whose surviving interstitials lie in two or more flat sheets (hcp_sheets.py) is
# first read sheet by sheet. Each sheet has a local Burgers reading and a fitted plane. For a coherent
# full-vector population, the atom budget also tests a single continuous parent.
HCP_SHEET_SPLIT = True
HCP_SHEET_COMPOSITE_SLAB_C = 0.5     # half thickness, in c, of the slab a sheet's composite takes vacancies from


def _split_lines_by_contiguity(compLines, cascade, cid, nn1,
                               thresh_mult=LOOP_CONTIGUITY_NN_MULT, sites_only=False):
    """Split a component's lines into spatially-connected sub-groups.

    Returns a list of index-lists (indices into ``compLines``), largest sub-group
    first. A contiguous component returns ``[list(range(len(compLines)))]`` — a
    single group covering every line — so the common case is a cheap pass-through
    that leaves downstream processing byte-for-byte identical.

    Two lines land in the same sub-group iff the nearest distance between their
    lattice sites is < ``thresh_mult * nn1`` (transitively), evaluated with PBC.

    By default every point of a line is used (sites and the displaced atoms of
    the dumbbell). ``sites_only=True`` uses the lattice sites alone (coordinate
    flag 0), as the criterion is stated; it is used for components resolved by
    the variant -> parent table, whose bond-directed dumbbell atoms reach
    ~1.5 A beyond their sites and bridge neighbouring sheets.
    """
    n_lines = len(compLines)
    all_idx = list(range(n_lines))
    if n_lines < 2 or not (nn1 and nn1 > 0):
        return [all_idx]

    clusterLi = cascade['clusters'][cid]
    coords = cascade['coords']
    n_coords = len(coords)

    # Union of the component's lattice sites (local cluster indices), plus a map
    # from each line to the rows (in ``pts``) of its own sites. Lines expose their
    # sites as 'mainPoints' (tuples) or 'points' (tuples or bare local indices).
    row_of_local = {}
    pts = []
    line_rows = []
    for ln in compLines:
        mp = ln.get('mainPoints')
        if sites_only:
            # The doubly occupied site of a dumbbell is listed in 'points'
            # (mainPoints holds its atoms); keep both and filter to sites below.
            mp = list(ln.get('points') or []) + list(mp or [])
        if not mp:
            mp = ln.get('points') or []
        rows = []
        for p in mp:
            li = p[1] if isinstance(p, (list, tuple)) else p
            r = row_of_local.get(li)
            if r is None:
                gi = clusterLi[li] if li < len(clusterLi) else None
                if gi is None or gi >= n_coords:
                    continue
                if sites_only and coords[gi][3] != 0:
                    continue
                r = len(pts)
                row_of_local[li] = r
                pts.append(coords[gi][:3])
            rows.append(r)
        line_rows.append(rows)

    n = len(pts)
    if n < 3:
        return [all_idx]
    pts = np.asarray(pts, dtype=float)
    box = np.asarray(cascade.get('box', [0, 0, 0]), dtype=float)
    r = float(thresh_mult * nn1)
    try:
        if box.size >= 3 and np.all(box[:3] > 0):
            tree = KDTree(np.mod(pts, box[:3]), boxsize=box[:3])
        else:
            tree = KDTree(pts)
        pairs = tree.query_pairs(r, output_type='ndarray')
    except Exception:
        return [all_idx]
    if len(pairs) == 0:
        return [all_idx]  # too sparse to judge reliably — leave the component intact
    graph = coo_matrix((np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
                       shape=(n, n))
    n_comp, plabels = connected_components(graph, directed=False)
    if n_comp <= 1:
        return [all_idx]

    # Assign each line to the sub-group holding most of its lattice sites.
    groups = {}
    for i, rows in enumerate(line_rows):
        if not rows:
            continue
        lab = int(np.bincount(plabels[rows]).argmax())
        groups.setdefault(lab, []).append(i)
    if len(groups) <= 1:
        return [all_idx]
    # Largest sub-group (by number of distinct lattice sites) first.
    site_counts = np.bincount(plabels)
    return [idxs for _, idxs in
            sorted(groups.items(), key=lambda kv: site_counts[kv[0]], reverse=True)]


def _revert_unpromoted_variants(distLines, cascade, dist_thresh):
    """FCC: lines reading a <411> variant outside a promoted group (see
    ParentTable.promote_variants) get back their legacy reading. The decision
    is recorded on the line (forceAlign['variant_reverted'])."""
    table = get_parent_table(cascade)
    if table is None or table.promote is None:
        return []
    from .parent_directions import line_reading
    names = [line_reading(ln.get('forceAlign', {}), table) for ln in distLines]
    if not any(table.is_variant(n) for n in names):
        return []
    anchors = np.array([ln['forceAlign']['eq'].r for ln in distLines], dtype=float)
    promoted, recs = table.promote_variants(names, anchors, cascade.get('box', [0, 0, 0]),
                                            dist_thresh * table.shared_edge_scale)
    for i, (ln, nm) in enumerate(zip(distLines, names)):
        if table.is_variant(nm) and i not in promoted and 'legacy' in ln['forceAlign']:
            legacy = dict(ln['forceAlign']['legacy'])
            legacy['variant_reverted'] = nm
            ln['forceAlign'] = legacy
    return recs


def _resolve_parent_components(mask, distLines, table, cascade, dist_thresh, eff_method, allLinesR,
                               min_size, kdtree_query_mult=2.0, family=None, line_group=None):
    """Re-form the components of table primitives so each follows one parent.

    ``mask`` is the unchanged strict adjacency (identical snapped direction,
    perpendicular distance about it). Primitives that the variant -> parent
    table knows (HCP non-basal half-steps, c+a, c) are regrouped with
    ``ParentTable.parent_components``: two primitives with different readings
    whose parent sets intersect are joined when their perpendicular distance
    about the shared parent is below ``dist_thresh`` (same anchors as the strict
    test), and a component keeps one parent throughout. Edges of every other
    line (basal <a>, unmatched) are untouched. Dense backends test all pairs
    (infinite-line semantics, like fast2); kdtree restricts the test to pairs
    whose anchors are within its query radius.

    Returns (mask, records) where records maps each resolved component's member
    indices to its parent/resultant.
    """
    from .parent_directions import line_reading
    names = [line_reading(ln.get('forceAlign', {}), table) for ln in distLines]
    known = np.array([nm is not None for nm in names], dtype=bool)
    if known.sum() < 2:
        return mask, []
    # Shared-parent edges are measured about the parent; the table may scale the
    # threshold (FCC: neighbouring rows about <111> are exactly nn apart).
    dist_thresh = dist_thresh * table.shared_edge_scale
    box = cascade.get('box', [0, 0, 0])
    candidates = None
    if eff_method == 'kdtree':
        R = np.asarray(allLinesR, dtype=float)
        bx = np.asarray(box, dtype=float).ravel()
        try:
            if bx.size >= 3 and np.all(bx[:3] > 0):
                tree = KDTree(np.mod(R, bx[:3]), boxsize=bx[:3])
            else:
                tree = KDTree(R)
            pr = tree.query_pairs(kdtree_query_mult * dist_thresh, output_type='ndarray')
        except Exception:
            pr = np.zeros((0, 2), dtype=int)
        candidates = (pr[:, 0], pr[:, 1])
    shared = table.shared_parent_edges(names, allLinesR, box, dist_thresh, candidates=candidates)
    if line_group is not None:
        # sheets of one cluster are resolved apart: no shared-parent edge between lines of different sheets
        _same = [k for k, (i, j) in enumerate(zip(shared[0], shared[1])) if line_group[i] == line_group[j]]
        shared = ([shared[0][k] for k in _same], [shared[1][k] for k in _same], [shared[2][k] for k in _same])
    dense = isinstance(mask, np.ndarray)
    M = coo_matrix(mask) if dense else mask.tocoo()
    sel = (M.row < M.col) & known[M.row] & known[M.col]
    strict_pairs = np.c_[M.row[sel], M.col[sel]]
    # Lines already decided as a family group (pair / lens / resultant) are
    # taken out of the per-parent resolution; a 'resultant' group is joined
    # as one component, pair/lens groups are emitted separately.
    dec, member_of = family if family else ([], {})
    if any(d['route'] == 'resultant' for d in dec):
        # A 'resultant' group has no cap geometry behind it. Its evidence of one
        # loop is the motif relation every loop rests on: rows of one
        # translation joined as neighbours (strict or shared-parent edges about
        # one parent). Without such a component of loop size the group is a
        # contiguous scatter of unrelated readings (e.g. the collapsed void
        # inside V05's <a> loop) and returns to the per-parent resolution.
        from .composite_caps import resultant_group_coherence
        whole = table.parent_components(names, strict_pairs, shared, min_size)
        for d in dec:
            if d['route'] != 'resultant':
                continue
            ok, d['coherence'] = resultant_group_coherence(d['members'], whole, min_size)
            if not ok:
                d['route'] = 'rejected_incoherent'
                for i in d['members']:
                    member_of.pop(i, None)
    if member_of:
        free = [nm if i not in member_of else None for i, nm in enumerate(names)]
        sel = np.array([i not in member_of and j not in member_of for i, j in strict_pairs], dtype=bool) \
            if len(strict_pairs) else np.zeros(0, bool)
        strict_pairs = strict_pairs[sel] if len(strict_pairs) else strict_pairs
        keep_sh = [k for k, (i, j) in enumerate(zip(shared[0], shared[1]))
                   if i not in member_of and j not in member_of]
        shared = ([shared[0][k] for k in keep_sh], [shared[1][k] for k in keep_sh],
                  [shared[2][k] for k in keep_sh])
    else:
        free = names
    comps = table.parent_components(free, strict_pairs, shared, min_size)
    for d in dec:
        if d['route'] == 'resultant':
            m = d['members']
            comps.append(dict(members=list(m), parent=d['b'], resultant=d['resultant'],
                              edges=list(zip(m[:-1], m[1:])), family_group=d))
    # Keep every edge not touching a table primitive; add the resolved edges.
    keep = ~(known[M.row] | known[M.col])
    rows = [M.row[keep]]
    cols = [M.col[keep]]
    for comp in comps:
        if comp['edges']:
            e = np.asarray(comp['edges'], dtype=int)
            rows += [e[:, 0], e[:, 1]]
            cols += [e[:, 1], e[:, 0]]
    r = np.concatenate(rows) if rows else np.zeros(0, int)
    c = np.concatenate(cols) if cols else np.zeros(0, int)
    n = len(distLines)
    out = coo_matrix((np.ones(len(r), dtype=bool), (r, c)), shape=(n, n))
    out = out.toarray() if dense else out.tocsr().astype(bool)
    return out, comps


def _loop_parent_label(lp, table):
    """Resolved Burgers translation (parent name) of a loop record, or None."""
    pr = lp.get('parent_resultant')
    if pr:
        return pr['label'] if pr.get('rule') == 'nearest_parent' else None
    o = lp.get('orient_full')
    if o is None:
        return None
    o = tuple(int(x) for x in np.ravel(o))
    for name in table.parents:
        idx = table.indices[name]
        if o == tuple(idx) or o == tuple(-x for x in idx):
            return name
    return None


def _line_sites(ln, cascade, cid):
    """Lattice sites (coordinate flag 0) of a line, current (unwrapped) coordinates."""
    cl = cascade['clusters'][cid]
    out = []
    for p in list(ln.get('points') or []) + list(ln.get('mainPoints') or []):
        li = p[1] if isinstance(p, (list, tuple)) else p
        if li < len(cl):
            row = cascade['coords'][cl[li]]
            if row[3] == 0:
                out.append(tuple(row[:3]))
    return list(dict.fromkeys(out))


def _line_survivors(lines, cascade, cid):
    """Surviving interstitials (coordinate flag 1, surviving 1) among the points of the given lines:
    (positions, cluster-local indices), current (unwrapped) coordinates, each atom once."""
    cl = cascade['clusters'][cid]
    seen = {}
    for ln in lines or []:
        pts = list(ln.get('mainPoints') or ln.get('points') or [])
        if ln.get('subLine'):
            pts += list(ln['subLine'].get('points') or [])
        for p in pts:
            li = p[1] if isinstance(p, (list, tuple)) else p
            if li in seen or li >= len(cl):
                continue
            row = cascade['coords'][cl[li]]
            if row[3] == 1 and len(row) > 5 and row[5] == 1:
                seen[li] = tuple(row[:3])
    return np.asarray(list(seen.values()), float).reshape(-1, 3), list(seen.keys())


def _cut_between_groups(mask, group):
    """The line adjacency without the links between lines of different groups (dense array or sparse)."""
    group = np.asarray(group)
    if isinstance(mask, np.ndarray):
        return np.where(group[:, None] == group[None, :], mask, False).astype(mask.dtype)
    M = mask.tocoo()
    keep = group[M.row] == group[M.col]
    return coo_matrix((M.data[keep], (M.row[keep], M.col[keep])), shape=M.shape).tocsr()


def _cluster_sheets(cascade, cid, lines):
    """Flat sheets of the surviving interstitials of an HCP interstitial cluster (hcp_sheets.split_sheets) and
    the sheet of every line. None when the cluster has fewer than two sheets: such a cluster is processed
    exactly as before.

    A line belongs to the sheet that holds most of its surviving interstitials. A line with none in any sheet
    joins the sheet whose plane is nearest to its mean position when that is within HCP_SHEET_ADOPT_C c of the
    plane and within HCP_SHEET_LINK_A a of an atom of the sheet; otherwise it is in no sheet (group -1) and is
    grouped only with other such lines.
    Returns dict(group=(n_lines,) int array, sheets=[...], n_atoms, n_assigned).
    """
    if not HCP_SHEET_SPLIT:
        return None
    from .hcp_sheets import HCP_SHEET_ADOPT_C, HCP_SHEET_LINK_A, HCP_SHEET_MIN_ATOMS, split_sheets
    cl = cascade['clusters'][cid]
    coords = cascade['coords']
    local = [i for i, g in enumerate(cl) if coords[g][3] == 1 and len(coords[g]) > 5 and coords[g][5] == 1]
    a, c = float(cascade.get('lat_param') or 0.0), float(cascade.get('lat_c') or 0.0)
    if len(local) < 2 * HCP_SHEET_MIN_ATOMS or a <= 0 or c <= 0:
        return None
    P = np.array([coords[cl[i]][:3] for i in local], float)
    res = split_sheets(P, a, c)
    sheets = res['sheets']
    if len(sheets) < 2:
        return None
    label_of = {li: int(lab) for li, lab in zip(local, res['labels'])}
    trees = [KDTree(P[sh['indices']]) for sh in sheets]
    for sh in sheets:
        sh['rows'] = [int(cl[local[i]]) for i in sh['indices']]     # rows of cascade['coords']
    group = -np.ones(len(lines), dtype=int)
    for k, ln in enumerate(lines):
        votes = [label_of[i] for i in _line_survivors([ln], cascade, cid)[1] if label_of.get(i, -1) >= 0]
        if votes:
            group[k] = int(np.bincount(votes).argmax())
            continue
        pts = _line_sites(ln, cascade, cid)
        if not pts:
            pts = [tuple(coords[cl[li]][:3]) for li in
                   (q[1] if isinstance(q, (list, tuple)) else q
                    for q in (ln.get('mainPoints') or ln.get('points') or [])) if li < len(cl)]
        if not pts:
            continue
        m = np.asarray(pts, float).mean(axis=0)
        best = None
        for j, sh in enumerate(sheets):
            h = abs(float((m - sh['centre']) @ sh['normal']))
            if h <= HCP_SHEET_ADOPT_C * c and trees[j].query(m)[0] <= HCP_SHEET_LINK_A * a \
                    and (best is None or h < best[0]):
                best = (h, j)
        if best is not None:
            group[k] = best[1]
    return dict(group=group, sheets=sheets, n_atoms=len(local), n_assigned=int((res['labels'] >= 0).sum()))


def _sheet_record(sheet_info, members):
    """What a loop records about its sheet: index (-1 = lines in no sheet), the number of sheets of the
    cluster, the sheet's surviving interstitials and its fitted plane."""
    g = sheet_info['group'][np.asarray(list(members), dtype=int)]
    idx = int(np.bincount(g + 1).argmax()) - 1
    rec = dict(index=idx, n_sheets=len(sheet_info['sheets']), cluster_survivors=int(sheet_info['n_atoms']),
               cluster_survivors_in_sheets=int(sheet_info['n_assigned']), lines_in_sheet=float((g == idx).mean()))
    if idx >= 0:
        sh = sheet_info['sheets'][idx]
        rec.update(n_atoms=int(len(sh['indices'])), n_core=int(len(sh['core_indices'])),
                   normal=[round(float(x), 5) for x in sh['normal']],
                   centre=[round(float(x), 3) for x in sh['centre']],
                   thickness_rms=round(float(sh['extents'][2]), 3))
    return rec


def _adopt_sheet_survivors(cascade, cid, member_rows, normal, centre, box=None, exclude=()):
    """Surviving interstitials outside cluster `cid` that continue its sheet.

    Candidates are free surviving interstitials and those of small clusters (net size of either sign up to
    HCP_ADOPT_MAX_CLUSTER); a larger cluster, interstitial or vacancy, keeps its atoms. One is adopted when it lies within HCP_ADOPT_HEIGHT_C c
    of the contour plane and within HCP_ADOPT_REACH_A a of a surviving interstitial of the loop or of an atom
    adopted before it. Rows in `exclude` (atoms another contour has adopted) are left. Returns (coordinate rows,
    positions brought next to `centre`). The cluster table is not changed.
    """
    coords = cascade['coords']
    a = float(cascade['lat_param'])
    c = float(cascade.get('lat_c') or a * math.sqrt(8.0 / 3.0))
    reach, height = HCP_ADOPT_REACH_A * a, HCP_ADOPT_HEIGHT_C * c
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    centre = np.asarray(centre, float)

    def near(points):
        points = np.asarray(points, float).reshape(-1, 3)
        if box is not None:
            b = np.asarray(box, float)[:3]
            on = b > 0
            points[:, on] -= b[on] * np.round((points[:, on] - centre[on]) / b[on])
        return points

    own = [int(i) for i in member_rows if coords[int(i)][3] == 1 and len(coords[int(i)]) > 5 and coords[int(i)][5] == 1]
    if len(own) < 3:
        return [], np.empty((0, 3))
    members = near([coords[i][:3] for i in own])
    sizes = cascade.get('cluster_sizes') or {}
    small = {}
    rows = []
    exclude = set(exclude)
    for i, row in enumerate(coords):
        if row[3] != 1 or len(row) <= 5 or row[5] != 1 or i in exclude:
            continue
        label = str(int(row[4]))
        if label == str(cid):
            continue
        if int(row[4]) >= 0:
            if label not in small:
                small[label] = abs(sizes.get(label, sizes.get(int(row[4]), 0))) <= HCP_ADOPT_MAX_CLUSTER
            if not small[label]:
                continue
        rows.append(i)
    if not rows:
        return [], np.empty((0, 3))
    rows = np.asarray(rows)
    cand = near([coords[i][:3] for i in rows])
    lo, hi = members.min(axis=0) - 4 * reach, members.max(axis=0) + 4 * reach
    keep = (np.abs((cand - centre) @ normal) <= height) & np.all((cand >= lo) & (cand <= hi), axis=1)
    rows, cand = rows[keep], cand[keep]
    taken = np.zeros(len(rows), bool)
    front = members
    while len(rows) and len(front):
        d = np.linalg.norm(cand[:, None, :] - front[None, :, :], axis=2).min(axis=1)
        new = (~taken) & (d <= reach)
        if not new.any():
            break
        taken |= new
        front = cand[new]
    return [int(i) for i in rows[taken]], cand[taken]


def _emit_projected_loop(cid, cascade, hulls, loops, lines, rec, lab, b_unit, table, cp, nn1, isHullArea,
                         alpha_value, inflation_factor, debug_hull, line_source, ltype, size, comp_label):
    """One loop on the mid-plane of a cap pair / lens.

    Member anchors are projected along b onto the mid-plane (``rec`` from
    composite_caps.cap_test); the existing border selection and alpha-shape
    contour run on those projected points with the habit fixed to the
    mid-plane; Burgers, character and length are computed as usual.
    """
    from .composite_caps import project_along_b
    n = np.asarray(rec['normal'], float)
    proxies = []
    for ln in lines:
        r = np.asarray(ln.get('forceAlign', {}).get('eq', ln['eq']).r, float)
        q = project_along_b(r[None, :], rec, b_unit)[0]
        eq = Line(Point(q), Point(q + n))
        proxies.append({'eq': eq, 'forceAlign': {'eq': eq, 'type1': ln['forceAlign'].get('type1')},
                        'defectCount': ln.get('defectCount', 0), 'id': ln.get('id')})
    border_mask, border_sel = _component_border_mask(
        proxies, np.zeros(len(proxies)), get_surface_neigh_limit('hcp', None), 'hcp', alpha_value)
    border = list(compress(proxies, border_mask))
    hm = rec.get('habit_match') or {}
    habit = {'normal': n, 'center': np.asarray(rec['mid_point'], float),
             'confidence': 'high' if hm.get('angle_deg', 90) <= 15 else 'low',
             'crystal_plane': {'family': hm.get('family') or 'mid-plane', 'type': 'composite_mid_plane'},
             'plane_indices': (cp._std_planes_4idx.get(hm.get('name')) if hm.get('name') else None),
             'angle_deviation': float(hm.get('angle_deg', 0.0)),
             'rms_distance': float(rec['axis_separation']) / 2.0}
    lst = loops.setdefault(cid, [])
    process_hull_and_loops(
        cid, lines, border, nn1, isHullArea, cascade, hulls, loops,
        sum(abs(int(x)) for x in table.indices[lab]), np.array(table.indices[lab]),
        alpha_value=alpha_value, inflation_factor=inflation_factor, is_significant=True,
        loop_index=len(lst), loop_type=ltype, line_source=line_source, component_size=size,
        comp_label=comp_label, n_sia=size, debug_plot=debug_hull, border_selection=border_sel,
        contour_source_lines=proxies, habit_plane_override=habit)


def _dissociated_parent(cid, cascade, hulls, loops, lines_data, budget, table, nn1, isHullArea, alpha_value,
                        inflation_factor, debug_hull, line_source, ltype):
    """One parent loop for an HCP interstitial population that is read in pieces (perfect-dislocation mode).

    The convention is that of dissociated loops in the cubic close-packed structures: where a loop of a full
    translation has split into partial loops, the perfect-dislocation result is the one parent loop, and the
    partial loops are the result of the partial mode. A <c+a> loop at temperature stands as one-layer c/2+p
    pieces several basal layers apart; each piece alone reads its half-step. When the population of the cluster
    names one c or c+a translation (hcp_rim.competing_sheets or pair_field_population) and no single contour
    was found, the members off the basal <a> rows are carried along that translation onto the plane normal to it and
    outlined once. The area carried along b does not depend on the plane, so the atoms test it: the parent is
    taken only when |A.b| / omega holds the population within the allowance of hcp_rim._cut_volume. A one-layer
    loop holds half of that and stays what it is, one partial loop. The pieces are kept on the parent
    (``dissociated['pieces']``). <a> contours stay beside it. In partial mode (``cascade['hcp_dissociated_as']``
    = 'partials', set by savi.easy) the pieces stay as the loops of the result and carry the parent they add up
    to (``partial_of``); the parent outline is then not a loop. Returns the record, stored as rim_budget['dissociated'].
    """
    from .hcp_rim import _cut_volume, _interstitials, parent_axis_share, PARENT_AXIS_SHARE, single_cut_coverage
    from .lines_misc import get_current_crystal_physics
    label = budget['variant']
    out = dict(parent=label, accepted=False)
    lst = loops.get(cid, [])
    if label not in table.parents or not isHullArea or not lst:
        return dict(out, reason='no_full_parent')
    own = [k for k, lp in enumerate(lst) if not lp.get('composite_child') and lp.get('hcp_composite_role') != 'member']
    pieces = [k for k in own if lst[k].get('composite') or lst[k]['burgers_type'] != '1/3<11-20>']
    beside = _interstitials([lst[k] for k in own if k not in pieces])
    lines = [l for l in lines_data['lines'] if 'del' not in l and 'parent' not in l
             and tuple((l.get('forceAlign') or {}).get('type4_canonical', (0, 0, 0, 0)))[3:] not in ((), (0,))]
    if len(pieces) < 2 or len(lines) < 10:
        return dict(out, reason='too_few_pieces_or_members')
    b_unit = np.asarray(table.unit(label), float)
    R = np.array([np.asarray(l.get('forceAlign', {}).get('eq', l['eq']).r, float) for l in lines])
    mid = R.mean(axis=0)
    # The cross-section of the glide cylinder: the pieces stand at different places along b, the area carried
    # along b is the same on every plane, and the plane normal to b gives the outline that does not depend on
    # where each piece stands (Zr 5 nm <c+a> loop at 300 K: 149 to 151 A in three states; on the mean plane of
    # the members 275 A).
    normal = b_unit
    along = ((R - mid) @ normal) / float(normal @ b_unit)
    rec = dict(normal=normal.tolist(), mid_point=mid.tolist(), axis_separation=float(2 * np.sqrt(np.mean(along ** 2))))
    population = int(budget['population']) - beside
    n_hulls, n_before = len(hulls.get(cid, [])), len(lst)
    _emit_projected_loop(cid, cascade, hulls, loops, lines, rec, label, b_unit, table,
                         get_current_crystal_physics(cascade), nn1, isHullArea, alpha_value, inflation_factor,
                         debug_hull, line_source, ltype, population, 'dissociated:' + label)
    lst = loops[cid]
    if len(lst) == n_before:
        return dict(out, reason='contour_failed')
    new = lst[-1]
    cut = _cut_volume([new], np.asarray(budget['vector_A'], float), cascade['lat_param'], cascade['lat_c'],
                      np.asarray(cascade['box'][:3], float))
    ok = cut is not None and abs(population - cut['implied_atoms']) <= cut['allowance_atoms']
    out.update(population=population, beside=beside, cut=cut, members=len(lines))
    reason = 'cut_does_not_hold_the_population'
    if ok and budget.get('basis') == 'pair_field_majority':
        # Option A of HD-003: two overlapping one-layer cuts whose pair fields name one parent are reported as
        # that parent, as dissociated loops are in the cubic close-packed analysis (PRINCIPLES P6, P7). E61 is
        # not applied; its measures are kept as evidence.
        out['displacement_axis_share'] = parent_axis_share(cascade, cid, b_unit)
        out['basis'] = 'pair_field_majority'
    if ok and budget.get('basis') == 'pair_field':
        share = parent_axis_share(cascade, cid, b_unit)
        out['displacement_axis_share'] = share
        if share is not None and share < PARENT_AXIS_SHARE:
            # A projected outline can fit the total atoms of two overlapping half-step cuts.
            # Keep their rims if the candidate axis also crosses multiply displaced rows.
            coverage = single_cut_coverage(cascade, dict(lines=lines), new, budget, cid=cid)
            out['row_coverage'] = coverage
            if coverage['repeated_column']:
                ok = False
                reason = 'overlapping_cuts_weak_parent_axis'
    if not ok:
        lst.pop()
        if cid in hulls and len(hulls[cid]) > n_hulls:
            del hulls[cid][n_hulls:]
        return dict(out, reason=reason)
    import os
    from .hcp_rim import parent_rule, PERFECT_MODES
    rule = parent_rule(cascade)
    if cascade.get('hcp_dissociated_as') == 'partials' or rule == 'dissociated':
        # Partial mode, and the dissociated sub-mode of perfect mode (HD-005): the partial loops are the result.
        # The pieces stay as they were read, and each carries the parent loop they add up to (its outline is kept
        # for the record, it is not a loop of this mode). ``whole``: hcp_layer_patches reports each sheet as one
        # partial loop with its most-read half-step (HD-003 option A, HD-005).
        parent = dict(parent=label, burgers_type=table.burgers_type[label], population=population,
                      implied_atoms=cut['implied_atoms'], allowance_atoms=cut['allowance_atoms'],
                      length=float(new['length']), points=np.asarray(new['points'], float).tolist(), pieces=len(pieces),
                      whole=rule in PERFECT_MODES and not os.environ.get('SAVI_HCP_DISS_DOMAINS'), rule=rule)
        lst.pop()
        if cid in hulls and len(hulls[cid]) > n_hulls:
            del hulls[cid][n_hulls:]
        for k in pieces:
            lst[k]['partial_of'] = parent
        return dict(out, accepted=True, shown='partials', reason='one_cut_holds_the_population', pieces=len(pieces))
    from .samuh import parent_resultant_for_lines
    new['parent_resultant'] = parent_resultant_for_lines(lines, 'hcp')
    new['dissociated'] = dict(
        parent=label, population=population, implied_atoms=cut['implied_atoms'], allowance_atoms=cut['allowance_atoms'],
        spread_along_b_A=rec['axis_separation'],
        pieces=[dict(burgers_type=lst[k].get('burgers_type'), burgers_name=lst[k].get('burgers_name'),
                     n_sia=lst[k].get('n_sia'), length=lst[k].get('length'), points=lst[k].get('points'),
                     composite=bool(lst[k].get('composite')), habit_plane=lst[k].get('habit_plane'),
                     coord_indices=lst[k].get('coord_indices')) for k in pieces])
    drop = set(pieces) | {k for k, lp in enumerate(lst[:-1]) if k not in own}      # the pieces and their children
    keep = [k for k in range(len(lst)) if k not in drop]
    if cid in hulls and len(hulls[cid]) == len(lst):
        hulls[cid] = [hulls[cid][k] for k in keep]
    loops[cid] = [lst[k] for k in keep]
    for i, lp in enumerate(loops[cid]):
        lp['loop_index'] = i
    return dict(out, accepted=True, shown='parent', reason='one_cut_holds_the_population', pieces=len(pieces))


def _cluster_pair_pool(linesData, cascade, cid):
    """Threshold (displaced atom - site) pairs of a cluster: (sites, displacements).

    Every two-point threshold line with one lattice site (flag 0) and one atom
    (flag 1); displacement = atom - site (minimum image), current coordinates.
    """
    cl = cascade['clusters'][cid]
    box = np.asarray(cascade.get('box', [0, 0, 0]), float)
    S, D = [], []
    for ln in (linesData or {}).get('linesT', []) or []:
        pts = ln.get('points') or []
        if len(pts) != 2:
            continue
        rows = [cascade['coords'][cl[i]] for i in pts if i < len(cl)]
        site = [r for r in rows if r[3] == 0]
        atom = [r for r in rows if r[3] == 1]
        if len(site) != 1 or len(atom) != 1:
            continue
        s = np.asarray(site[0][:3], float)
        d = np.asarray(atom[0][:3], float) - s
        if np.all(box[:3] > 0):
            d -= box[:3] * np.round(d / box[:3])
        S.append(s)
        D.append(d)
    return np.asarray(S, float).reshape(-1, 3), np.asarray(D, float).reshape(-1, 3)


def _component_burgers(compLines, table, cascade, cid, pool, radius):
    """Pair-field and dumbbell-axis estimates for one table component."""
    from .composite_caps import (resultant_margin, pair_resultant, burgers_choice, _pairs_near,
                                 burgers_reading, bond_class_estimate, apply_reading, lattice_a)
    from .parent_directions import line_reading
    all_names = [line_reading(ln.get('forceAlign', {}), table) for ln in compLines]
    names = [n for n in all_names if n is not None]
    sites = [xyz for ln in compLines for xyz in _line_sites(ln, cascade, cid)]
    sites = np.asarray(sites, float).reshape(-1, 3)
    triad = resultant_margin(table, names) if names else None
    idx = _pairs_near(sites, pool, radius)
    pr = pair_resultant(np.asarray(pool[1])[idx] if len(idx) else np.zeros((0, 3)), table)
    lab, src, conf, note = burgers_choice(triad, pr)
    rd = None
    if src != 'pure_variant':
        rd = burgers_reading(pr, bond_class_estimate(names, table, lattice_a(table)), len(names),
                             len(all_names), table, triad)
        if lab is not None or rd['kind'] != 'undetermined':
            lab, src, conf = apply_reading(rd, lab, src, conf)
    return dict(label=lab, burgers_source=src, confidence=conf, note=note, resultant=triad, pair_field=pr,
                reading=rd)


def _vacancy_pair_parent(compLines, table, cascade, cid, pool, radius):
    """Translation of an HCP vacancy component from its pair field, when its lines read a c or c+a parent.

    The vacancies of a c loop and of a c+a loop on the basal plane are the same two basal layers; only the
    displacement of the atoms around them tells the two apart (Zr 5 nm vacancy <c+a> loop as built: 2475 pairs,
    resultant along the constructed <11-23> to 0.0 deg, every vacancy line reads [0001]). A decisive pair field
    that names another c or c+a parent than the lines gives the translation; this is the rule that a decisive
    pair field overrides the members (composite_caps.burgers_reading), applied to vacancy lines. After
    relaxation the pairs of such a loop are in-plane fault shifts, which the pair field leaves out, and the
    reading of the lines stands. Returns dict(label, pair_field, lines_read) or None."""
    from .composite_caps import pair_resultant, _pairs_near
    from .parent_directions import line_reading
    names = {line_reading(ln.get('forceAlign', {}), table) for ln in compLines}
    if pool is None or not names or not names <= set(table.parents):
        return None
    sites = np.asarray([xyz for ln in compLines for xyz in _line_sites(ln, cascade, cid)], float).reshape(-1, 3)
    idx = _pairs_near(sites, pool, radius)
    pr = pair_resultant(np.asarray(pool[1])[idx] if len(idx) else np.zeros((0, 3)), table)
    if not pr.get('decisive') or pr['nearest_parent'] in names:
        return None
    return dict(label=pr['nearest_parent'], pair_field=pr, lines_read=sorted(names))


def _record_reading(lp, reading, lines, table, cascade, cid):
    """Write the label decision, layer purity and content closure into a loop record.

    closure = A |b.n| / (N Omega): contour area A (hull_area) on the projection
    plane n, b = the orientation parent (c for a transformed object), N = the
    loop's defect count, Omega = sqrt(3)/4 a^2 c. 1 = the contour holds the N
    inserted atoms as one sheet of content b.n.
    """
    from .composite_caps import TRANSFORMED_LABEL, UNDETERMINED_LABEL, layer_purity, lattice_a
    from .parent_directions import line_reading
    if reading is None:
        return
    rec = dict(reading)
    names, sites = [], []
    for ln in lines:
        nm = line_reading(ln.get('forceAlign', {}), table)
        for xyz in _line_sites(ln, cascade, cid)[:1]:
            names.append(nm)
            sites.append(xyz)
    c = float(table.parents['<c>'][2])
    a = lattice_a(table)
    rec['layers'] = layer_purity(names, sites, c)
    pj = lp.get('projection') or {}
    pr = lp.get('parent_resultant') or {}
    lab = pr.get('label')
    N = float(lp.get('component_size') or 0)
    if 'normal' in pj and lab in table.parents and N > 0:
        n = np.asarray(pj['normal'], float)
        n = n / np.linalg.norm(n)
        b = np.asarray(table.parents[lab], float)
        rec['closure'] = float(lp.get('hull_area') or 0.0) * abs(float(b @ n)) / (N * np.sqrt(3.0) / 4.0 * a * a * c)
    lp['burgers_reading'] = rec
    if reading['kind'] == 'transformed':
        lp['burgers_type'] = TRANSFORMED_LABEL
    elif reading['kind'] == 'undetermined':
        lp['burgers_type'] = UNDETERMINED_LABEL


def composite_id(cid, lp):
    """Frame-unique id of a loop: '<cluster>:<loop_index>' (loop_index restarts per cluster)."""
    return f"{cid}:{lp.get('loop_index')}"


def _composites_for_cluster(cid, cascade, loops, table, alpha_value=None, inflation_factor=None, composite_plane="fitted",
                            sheet_info=None):
    """Every interstitial loop of this cluster whose reading is 'transformed' becomes one composite
    (composite_caps.build_composite): label COMPOSITE_LABEL, drawn on its basal footprint (points =
    largest outer outline at the object's mid-height), outer-rim segments with their content class.
    Small <a> loops and smaller transformed pieces of the same cluster whose centroid lies on the
    footprint (within a) and within c of the object's height range stay as found and are attached as
    child segments (``composite_child``); loop statistics count them under the composite.
    Entered only from the transformed reading: standard c / c+a loops, <a>, FCC, BCC and vacancy
    loops never reach it.
    """
    from .composite_caps import (build_composite, contains_point, lattice_a, COMPOSITE_CHILD_MAX,
                                 COMPOSITE_LABEL, COMPOSITE_NAME)
    cl_loops = loops.get(cid) or []
    cand = [lp for lp in cl_loops if (lp.get('burgers_reading') or {}).get('kind') == 'transformed'
            and lp.get('loop_type', 'interstitial') == 'interstitial']
    if not cand:
        return
    a = lattice_a(table)
    c = float(table.parents['<c>'][2])
    box = np.asarray(cascade.get('box', [0, 0, 0]), float)[:3]
    coords = cascade['coords']

    def centroid(lp, ref):
        rows = [int(i) for i in lp.get('coord_indices') or [] if coords[int(i)][3] == 0]
        if not rows:
            P = np.asarray(lp.get('points') if lp.get('points') is not None else [], float).reshape(-1, 3)
        else:
            P = np.array([coords[i][:3] for i in rows], float)
        if not len(P):
            return None
        if np.all(box > 0):
            P = ref + (P - ref) - box * np.round((P - ref) / box)
        return P.mean(axis=0)

    for lp in sorted(cand, key=lambda l: -(l.get('component_size') or 0)):
        if lp.get('composite_child'):
            continue
        # the matched plane of the family (variant), so an own-plane composite is drawn on the plane that was fitted
        habit = (lp.get('habit_plane') or {}).get('variant') or (lp.get('habit_plane') or {}).get('indices')
        # A loop of one sheet of a multi-sheet cluster: its object is that sheet's interstitials and the
        # vacancies within c/2 of its plane. Lines in no sheet stay as found (no composite object).
        slab = None
        if sheet_info is not None and lp.get('sheet'):
            _k = lp['sheet']['index']
            if _k < 0:
                continue
            _sheet = sheet_info['sheets'][_k]
            slab = dict(centre=_sheet['centre'], normal=_sheet['normal'], half=HCP_SHEET_COMPOSITE_SLAB_C * c,
                        rows=set(_sheet['rows']))
        rec = build_composite(cascade, cid, lp, a, c, alpha=alpha_value, inflation=inflation_factor, habit=habit,
                              composite_plane=composite_plane, slab=slab)
        if rec is None or rec['footprint']['outline'] is None:
            lp['composite'] = dict(label=COMPOSITE_LABEL, name=COMPOSITE_NAME, status='no footprint')
            continue
        pts0 = lp.get('points')
        rec['pre_composite'] = dict(length=lp.get('length'), hull_area=lp.get('hull_area'),
                                    habit_plane=lp.get('habit_plane'),
                                    n_points=0 if pts0 is None else len(pts0))
        outline = np.asarray(rec['footprint']['outline'], float)
        ref = outline.mean(axis=0)
        for other in cl_loops:
            if other is lp or other.get('composite') or other.get('composite_child'):
                continue
            if lp.get('sheet') and other.get('sheet') and lp['sheet']['index'] != other['sheet']['index']:
                continue                                           # a child segment lies in its parent's sheet
            lab = str(other.get('burgers_type'))
            is_a = '11-20' in lab
            if not (is_a or other in cand) or (other.get('component_size') or 0) > COMPOSITE_CHILD_MAX:
                continue
            xyz = centroid(other, ref)
            if xyz is None or not contains_point(rec, xyz, a, c):
                continue
            other['composite_child'] = dict(parent_composite=composite_id(cid, lp), parent_loop_index=lp.get('loop_index'),
                                            parent_cluster=str(cid), centroid=np.round(xyz, 3).tolist(),
                                            role='<a> child segment' if is_a else 'transformed piece')
            rec['children'].append(composite_id(cid, other))       # ids only; the child loop is the record
        rec['id'] = composite_id(cid, lp)
        lp['composite'] = rec
        lp['burgers_type'] = COMPOSITE_LABEL
        lp['burgers_name'] = COMPOSITE_NAME
        lp['points'] = outline
        lp['length'] = rec['footprint']['outline_length']     # same contour rule and length as every loop
        lp['hull_area'] = rec['footprint']['outline_area']
        if rec.get('drawn_on') == 'own plane':
            hb = tuple(rec['plane']['indices'])
            lp['habit_plane'] = dict(indices=hb, family=rec['plane']['family'], type='composite_own_plane',
                                     confidence='fitted habit')
        else:
            lp['habit_plane'] = dict(indices=(0, 0, 0, 1), family='{0001}', type='composite_basal_footprint',
                                     confidence='footprint')


def layer_patch_builder(cascade, nn1, alpha_value, inflation_factor):
    """Contour builder for one half-step patch (hcp_layer_patches): the patch's lines, border by the HCP
    outline rule, contour on the basal plane at the patch's mean site height, Burgers orientation = the patch's
    half-step. Clusters across the periodic boundary are unwrapped for the build and restored after; the plane
    passes through the patch's mean site position, so the outline keeps the patch's own periodic image."""
    from .hcp_layer_patches import basal_habit
    from .parent_directions import HALF_STEP_4IDX

    def build(cid, lines, name, loop_type):
        if len(lines) < 3:
            return None
        box = np.asarray(cascade.get('box', [0, 0, 0]), float)[:3]
        cl = cascade['clusters'][cid]
        saved = None
        if np.all(box > 0):
            pts = [cascade['coords'][gi][:3] for gi in cl]
            unw = _minimum_span_unwrap(pts, box)
            if np.any(np.abs(np.asarray(unw) - np.asarray(pts, float)) > 1e-8):
                saved = {gi: list(cascade['coords'][gi][:3]) for gi in cl}
                for gi, q in zip(cl, unw):
                    for d in range(3):
                        cascade['coords'][gi][d] = float(q[d])
        try:
            sites = [cascade['coords'][cl[li]][:3] for ln in lines for li in
                     [p[1] if isinstance(p, (list, tuple)) else p for p in (ln.get('points') or [])] if li < len(cl)]
            if not sites:
                return None
            centre = np.mean(np.asarray(sites, float), axis=0)   # on the patch: the outline's periodic image follows it
            mask, sel = _component_border_mask(lines, np.zeros(len(lines)), get_surface_neigh_limit('hcp', None),
                                               'hcp', alpha_value)
            border = list(compress(lines, mask))
            if len(border) < 3:
                border = list(lines)
            idx4 = np.array(HALF_STEP_4IDX[name])
            size = _component_size_for_loop(lines, loop_type)
            tmp_loops, tmp_hulls = {}, {}
            process_hull_and_loops(cid, lines, border, nn1, True, cascade, tmp_hulls, tmp_loops,
                                   int(np.sum(np.abs(idx4))), idx4, alpha_value=alpha_value,
                                   inflation_factor=inflation_factor, is_significant=True, loop_index=0,
                                   loop_type=loop_type, line_source='layer_patch', component_size=size,
                                   comp_label=None, n_sia=size, debug_plot=False, border_selection=sel,
                                   contour_source_lines=lines, habit_plane_override=basal_habit(centre))
            got = tmp_loops.get(cid) or []
            if not got:
                return None
            return got[-1]
        finally:
            if saved is not None:
                for gi, q in saved.items():
                    cascade['coords'][gi][0], cascade['coords'][gi][1], cascade['coords'][gi][2] = q

    return build


def _vacancy_composites(cascade, loops, composite_plane="fitted"):
    """Relaxed HCP vacancy regions with shifted stacking registry -> one vacancy composite per cluster
    (composite_caps.vacancy_composite). Clusters that already hold a loop larger than a child are left as
    they are; small loops on the composite become its children. HCP only; frame-level, after all loops."""
    from .composite_caps import vacancy_composite, contains_point, COMPOSITE_CHILD_MAX, COMPOSITE_LABEL, COMPOSITE_NAME
    if not cascade.get('clusters') or not len(cascade.get('co_defects', [])):
        return
    a, c = float(cascade.get('lat_param') or 0), float(cascade.get('lat_c') or 0)
    if a <= 0 or c <= 0:
        return
    box = np.asarray(cascade.get('box', [0, 0, 0]), float)[:3]
    coords = cascade['coords']
    # sites of interstitial loops: a registry region linked to them (object linkage, 2 nn) is the Wigner-Seitz
    # image of that loop's row displacements (row-displacement Frenkel pairs), not a vacancy loop
    from scipy.spatial import cKDTree
    isites = [coords[int(i)][:3] for g in loops.values() for lp in g if lp.get('loop_type') == 'interstitial'
              for i in (lp.get('coord_indices') or []) if coords[int(i)][3] == 0]
    link = 2.0 * min(a, np.sqrt(a * a / 3 + c * c / 4)) + 0.1
    itree = None
    if isites:
        W = np.asarray(isites, float)
        if np.all(box > 0):
            W = np.mod(W, box)
            W[W >= box] = 0.0
            itree = cKDTree(W, boxsize=box)
        else:
            itree = cKDTree(W)
    for cid in list(cascade['clusters']):
        cl_loops = loops.get(cid) or []
        if any((lp.get('component_size') or 0) > COMPOSITE_CHILD_MAX for lp in cl_loops):
            continue
        rec = vacancy_composite(cascade, cid, a, c, MIN_SIZE_FOR_LOOP, composite_plane=composite_plane)
        if rec is None:
            continue
        if itree is not None:
            from .composite_caps import vacancy_region
            st = vacancy_region(cascade, cid, a, c)
            V = np.vstack([st['_vac'], st['_reg']])
            if np.all(box > 0):
                V = np.mod(V, box)
                V[V >= box] = 0.0
            if len(V) and float(itree.query(V)[0].min()) <= link:
                continue
        X = np.asarray(rec['footprint']['outline'], float)
        if np.all(box > 0):                       # place the drawing with its centroid inside the box
            shift = box * np.floor(X[:-1].mean(axis=0) / box)
            X = X - shift
            rec['footprint']['outline'] = X.tolist()
            rec['segments'][0]['points'] = X.tolist()
            rec['plane']['origin'] = (np.asarray(rec['plane']['origin']) - shift).round(4).tolist()
            rec['z_range'] = [z - shift[2] for z in rec['z_range']]
        lp = dict(loop_index=len(cl_loops), loop_type='vacancy', points=X, length=rec['rim_length'],
                  hull_area=rec['footprint']['outline_area'], burgers_type=COMPOSITE_LABEL,
                  burgers_name=COMPOSITE_NAME, component_size=rec['content']['net_vacancies'],
                  n_sia=0, is_significant=True, orient=0, line_source='vacancy_registry',
                  habit_plane=dict(indices=tuple(rec['plane']['indices']), family=rec['plane']['family'],
                                   type='composite_basal_footprint' if composite_plane == 'basal' else 'composite_own_plane',
                                   confidence='footprint' if composite_plane == 'basal' else 'region thinnest direction'),
                  composite=rec)
        rec['id'] = f"{cid}:{lp['loop_index']}"
        for other in cl_loops:
            rows = [int(i) for i in other.get('coord_indices') or [] if coords[int(i)][3] == 0]
            if not rows:
                continue
            P = np.array([coords[i][:3] for i in rows], float)
            ref = np.asarray(rec['plane']['origin'])
            if np.all(box > 0):
                P = ref + (P - ref) - box * np.round((P - ref) / box)
            xyz = P.mean(axis=0)
            if contains_point(rec, xyz, a, c):
                other['composite_child'] = dict(parent_composite=rec['id'], parent_loop_index=lp['loop_index'],
                                                parent_cluster=str(cid), centroid=np.round(xyz, 3).tolist(),
                                                role='child segment of a vacancy composite')
                rec['children'].append(f"{cid}:{other.get('loop_index')}")
        loops.setdefault(cid, []).append(lp)


def _family_group_decisions(distLines, names, table, cascade, cid, nn1, loop_type, pool=None, line_group=None):
    """Site-contiguous groups of non-basal table primitives and their decisions.

    All half-steps, straight c and straight c+a primitives form one family for
    component formation: lines whose lattice sites are within
    LOOP_CONTIGUITY_NN_MULT * nn1 (single linkage, PBC) form one group whatever
    their readings. Groups of one straight reading are left to the unchanged
    path. Each other group is decided by composite_caps.decide_family_groups:
    'pair' (two groups = two caps), 'lens' (one group = both caps), or
    'resultant' (no cap geometry, decisive resultant); undecided groups fall back
    to the per-parent resolution.
    Returns (decisions, member_of) with member_of: line index -> decision index.
    """
    from .composite_caps import decide_family_groups
    from .lines_misc import get_current_crystal_physics
    cp = get_current_crystal_physics(cascade)
    idx = [i for i, nm in enumerate(names) if nm is not None]
    if len(idx) < MIN_SIZE_FOR_LOOP:
        return [], {}
    site_rows, owner = [], []
    for i in idx:
        for xyz in _line_sites(distLines[i], cascade, cid):
            site_rows.append(xyz)
            owner.append(i)
    if len(site_rows) < 2:
        return [], {}
    P = np.asarray(site_rows, float)
    box = np.asarray(cascade.get('box', [0, 0, 0]), float)
    if box.size >= 3 and np.all(box[:3] > 0):
        tree = KDTree(np.mod(P, box[:3]), boxsize=box[:3])
    else:
        tree = KDTree(P)
    pr = tree.query_pairs(LOOP_CONTIGUITY_NN_MULT * nn1, output_type='ndarray')
    owner = np.asarray(owner)
    if line_group is not None and len(pr):
        # sheets of one cluster are decided apart (see HCP_SHEET_SPLIT)
        pr = pr[line_group[owner[pr[:, 0]]] == line_group[owner[pr[:, 1]]]]
    li = np.r_[owner[pr[:, 0]], idx] if len(pr) else np.asarray(idx)
    lj = np.r_[owner[pr[:, 1]], idx] if len(pr) else np.asarray(idx)
    n = len(distLines)
    _, lab = connected_components(coo_matrix((np.ones(len(li), bool), (li, lj)), shape=(n, n)), directed=False)
    groups = []
    for root in np.unique(lab[idx]):
        mem = [i for i in idx if lab[i] == root]
        if len(mem) < MIN_SIZE_FOR_LOOP:
            continue
        nm = [names[i] for i in mem]
        if len(set(nm)) < 2 and not any(table.is_variant(x) for x in nm):
            continue  # one straight direction: unchanged path
        sites = np.asarray(sorted(set(xyz for i in mem for xyz in _line_sites(distLines[i], cascade, cid))), float)
        sites = sites.reshape(-1, 3)
        if len(sites) > 1:  # contiguous across the box: one periodic image
            sites = sites[0] + (sites - sites[0]) - box * np.round((sites - sites[0]) / np.where(box > 0, box, 1))
        groups.append(dict(key=len(groups), members=mem, names=nm, sites=sites,
                           n=int(_component_size_for_loop([distLines[i] for i in mem], loop_type))))
    site_area = np.sqrt(3.0) / 2.0 * cp.a * cp.a
    dec = decide_family_groups(groups, table, site_area, cp, pool=pool,
                               attach_radius=LOOP_CONTIGUITY_NN_MULT * nn1)
    member_of = {}
    for d_i, d in enumerate(dec):
        d['members'] = [i for k in d['keys'] for i in groups[k]['members']]
        d['group_sizes'] = [len(groups[k]['members']) for k in d['keys']]
        d['n'] = sum(groups[k]['n'] for k in d['keys'])
        for i in d['members']:
            member_of[i] = d_i
    return dec, member_of


def _composite_caps_for_cluster(cid, cascade, loops, hulls, emitted_lines, table, nn1, isHullArea,
                                alpha_value, inflation_factor, debug_hull, line_source):
    """Replace two facing caps of one c / c+a loop by one loop (composite_caps.py).

    Pieces are the loops of this cluster with the same resolved Burgers
    translation and defect sign. An accepted pair (or pair of groups) becomes
    one loop of the perfect family: size N1+N2, habit = the mid-plane, contour
    from the existing border/alpha-shape procedure on the member lines projected
    along b onto the mid-plane. The caps are kept as children in the record.
    Rejected tests are recorded on the pieces under 'composite_test'.
    """
    from .composite_caps import pair_caps, project_along_b
    from .lines_misc import get_current_crystal_physics
    cp = get_current_crystal_physics(cascade)
    site_area = np.sqrt(3.0) / 2.0 * cp.a * cp.a
    lst = loops[cid]
    by_key = {}
    for k, lp in enumerate(lst):
        lab = _loop_parent_label(lp, table)
        if lab is None or id(lp) not in emitted_lines:
            continue
        # caps of one loop lie in one sheet; None for a cluster that was not split into sheets
        by_key.setdefault((lab, lp.get('loop_type'), (lp.get('sheet') or {}).get('index', -9)), []).append(k)
    replace = []
    for (lab, ltype, _sheet), keys in sorted(by_key.items()):
        if len(keys) < 2:
            continue
        b_unit = table.unit(lab)
        pieces = []
        for k in keys:
            sites = []
            for ln in emitted_lines[id(lst[k])]:
                sites += _line_sites(ln, cascade, cid)
            pieces.append(dict(key=k, n=int(lst[k].get('component_size') or 0),
                               sites=np.asarray(sorted(set(sites)), float).reshape(-1, 3)))
        groups, rejected = pair_caps(pieces, b_unit, site_area, cp)
        for k, rec in rejected.items():
            lst[k]['composite_test'] = dict(rec, accepted=False)
        for g in groups:
            replace.append((lab, ltype, b_unit, g))
    if not replace or not isHullArea:
        return
    drop = set()
    for lab, ltype, b_unit, g in replace:
        members = g['top'] + g['bottom']
        rec = g['test']
        lines = [ln for k in members for ln in emitted_lines[id(lst[k])]]
        size = sum(int(lst[k].get('component_size') or 0) for k in members)
        before = len(lst)
        _emit_projected_loop(cid, cascade, hulls, loops, lines, rec, lab, b_unit, table, cp, nn1,
                             isHullArea, alpha_value, inflation_factor, debug_hull, line_source, ltype,
                             size, 'composite:' + '+'.join(str(lst[k].get('comp_label')) for k in members))
        if len(lst) == before:
            for k in members:
                lst[k]['composite_test'] = dict(rec, accepted=False, reasons=['contour_failed'])
            continue
        new = lst[-1]
        children = []
        for k in members:
            ch = lst[k]
            children.append(dict(side='top' if k in g['top'] else 'bottom',
                                 component_size=ch.get('component_size'), comp_label=ch.get('comp_label'),
                                 coord_indices=ch.get('coord_indices'), points=ch.get('points'),
                                 length=ch.get('length'), hull_area=ch.get('hull_area'),
                                 parent_resultant=ch.get('parent_resultant'), habit_plane=ch.get('habit_plane')))
        from .samuh import parent_resultant_for_lines
        new['parent_resultant'] = parent_resultant_for_lines(lines, 'hcp')
        new['composite'] = dict(kind='two_caps_one_loop', accepted=True, burgers_parent=lab,
                                test=rec, children=children,
                                perimeter_over_2piR=(float(new['length']) / (2 * np.pi * rec['R_content'])
                                                     if rec.get('R_content') else None))
        drop.update(members)
    if drop:
        keep = [k for k in range(len(lst)) if k not in drop]
        loops[cid] = [lst[k] for k in keep]
        if cid in hulls and len(hulls[cid]) == len(lst):
            hulls[cid] = [hulls[cid][k] for k in keep]
        for i, lp in enumerate(loops[cid]):
            lp['loop_index'] = i


def _minimum_span_unwrap(points, box):
    """Choose periodic images by cutting each axis at its largest empty gap.

    A finite cluster can be wider than half a box without crossing a boundary.
    Minimum-imaging every point against its first member cuts such a cluster
    through its interior. Only change images when the empty-gap cut actually
    reduces the coordinate span, and keep the nearest overall box image.
    """
    points = np.asarray(points, dtype=float)
    result = points.copy()
    if len(points) < 2:
        return result
    for dim, length in enumerate(box[:3]):
        if length <= 0:
            continue
        wrapped = np.mod(points[:, dim], length)
        ordered = np.sort(wrapped)
        gaps = np.diff(ordered, append=ordered[0] + length)
        gap_index = int(np.argmax(gaps))
        tolerance = 1e-10 * length
        if length - gaps[gap_index] >= np.ptp(points[:, dim]) - tolerance:
            continue
        cut = ordered[(gap_index + 1) % len(ordered)]
        unwrapped = wrapped + (wrapped < cut) * length
        unwrapped += np.round(np.mean(points[:, dim] - unwrapped) / length) * length
        result[:, dim] = unwrapped
    return result


def _cluster_spans_pbc(cascade, cid):
    """Check whether periodic images can reduce the cluster's coordinate span."""
    box = cascade.get('box', [0, 0, 0])
    if not any(b > 0 for b in box):
        return False
    coords = np.asarray([cascade['coords'][gi][:3] for gi in cascade['clusters'][cid]])
    if len(coords) < 2:
        return False
    unwrapped = _minimum_span_unwrap(coords, box)
    return bool(np.any(np.abs(unwrapped - coords) > 1e-8))


def _pbc_unwrap_cluster(cascade, cid):
    """Unwrap all member coords of *cid* in-place so they form a contiguous group.

    Returns a dict of {global_index: original_xyz_list} for later restoration.
    """
    box = cascade.get('box', [0, 0, 0])
    clusterLi = cascade['clusters'][cid]
    points = [cascade['coords'][gi][:3] for gi in clusterLi]
    unwrapped = _minimum_span_unwrap(points, box)
    saved = {}
    for gi, point in zip(clusterLi, unwrapped):
        saved[gi] = list(cascade['coords'][gi][:3])  # copy original
        for dim in range(3):
            cascade['coords'][gi][dim] = float(point[dim])
    # Also update eigen_features cache
    cascade['eigen_features'][cid]['coords'] = [
        list(cascade['coords'][gi][:3]) for gi in clusterLi
    ]
    return saved


def _pbc_restore_cluster(cascade, cid, saved):
    """Restore original coordinates after PBC-unwrapped processing."""
    for gi, orig in saved.items():
        cascade['coords'][gi][0] = orig[0]
        cascade['coords'][gi][1] = orig[1]
        cascade['coords'][gi][2] = orig[2]
    clusterLi = cascade['clusters'][cid]
    cascade['eigen_features'][cid]['coords'] = [
        list(cascade['coords'][gi][:3]) for gi in clusterLi
    ]


def _component_size_for_loop(lines, loop_type):
    """Return loop-size metric used for filtering/significance."""
    size = linesSizes(lines)
    return abs(size) if loop_type == 'vacancy' else size


def _hcp_loop_atoms(lines, cascade, cid):
    """Extra atoms of an HCP interstitial component: the surviving interstitials on its lines, at most the net
    content of the cluster."""
    found = len(_line_survivors(lines, cascade, cid)[1])
    net = (cascade.get('cluster_sizes') or {}).get(cid)
    return found if net is None else min(found, max(int(net), 0))


def _keep_large_hcp(size, lines, cascade, cid, loop_type):
    """The size of a component, or its extra atoms where the line count would drop a large HCP interstitial loop.

    The line count minus attached sites goes negative in a relaxed <c> or <c+a> loop, where most rows carry displaced
    pairs beside the extra atom. A component the line count keeps, and one of SMALL_UNREAD atoms or fewer, stay as they
    are, so no other decision changes. The sizes that are reported are set at the end (hcp_family_evidence.report_sizes)."""
    if size >= MIN_SIZE_FOR_LOOP or loop_type != 'interstitial' or get_structure(cascade) != 'hcp':
        return size
    from .hcp_collective import SMALL_UNREAD
    atoms = _hcp_loop_atoms(lines, cascade, cid)
    return atoms if atoms > SMALL_UNREAD else size


def _component_border_mask(lines, neighbor_counts, neighbor_limit, structure, alpha):
    """Keep cubic degree rules; use the actual outline for HCP components."""
    degree_mask = np.asarray(neighbor_counts).ravel() < neighbor_limit
    if structure != 'hcp':
        return degree_mask, None
    mask, info = geometric_boundary_mask([line['eq'].r for line in lines], alpha)
    info.update(degree_selected_lines=int(degree_mask.sum()), neighbor_limit=int(neighbor_limit))
    return mask, info

def analyze_loop_segment_character(loop_points_3d_coplanar, habit_plane_data, comp_obj, orient=None, orient_full=None, debug=False):
    """
    Analyze character of actual loop segments from projected loop points.
    
    Character is determined by angle between segment tangent and Burgers vector:
    - Edge: segment perpendicular to Burgers vector (angle → 90°)
    - Screw: segment parallel to Burgers vector (angle → 0°)
    - Mixed: in-between, classified by closeness to orthogonal vs parallel
    
    Args:
        loop_points_3d_coplanar: List of 3D points forming the loop perimeter
        habit_plane_data: Habit plane data with normal vector
        comp_obj: Component object containing detailed orientation information
        orient: Loop orientation equivalent sum value (fallback if comp_obj doesn't have detailed info)
        orient_full: Loop orientation full such as (0, 1, 0) or (0, 0, 1) etc.
        debug: Whether to print debug information for each segment
        
    Returns:
        Dictionary with segment character analysis
    """
    if not habit_plane_data or len(loop_points_3d_coplanar) < 3:
        return None
        
    points = np.array(loop_points_3d_coplanar)
    
    # Extract detailed Burgers vector from component data
    burgers_vector = None
    burgers_description = "unknown"
    
    from .lines_misc import get_current_crystal_physics
    cp = get_current_crystal_physics()

    # Try to get detailed orientation from comp_obj (result of findDislocationDirection)
    if orient_full is None:
        burgers_vectors = {
            3: np.array([1, 1, 1]),     # <111> direction  
            1: np.array([1, 0, 0]),     # <100> direction
            2: np.array([1, 1, 0]),     # <110> direction
        }
        burgers_vector = burgers_vectors.get(orient, np.array([1, 1, 1]))
        orient_name = {3: '<111>', 1: '<100>', 2: '<110>'}.get(orient, '<111>')
        burgers_description = orient_name
        if debug:
            logger.debug("Using fallback family-based orientation: %s", orient_name)
    else:
        burgers_vector = np.array(orient_full, dtype=float)
        # Handle HCP 4-index vectors
        if cp is not None and cp.structure == 'hcp' and burgers_vector.size == 4:
            burgers_vector = cp.direction_to_cartesian(burgers_vector, normalize=True)
        
        orient_name = {3: '<111>', 1: '<100>', 2: '<110>'}.get(orient, '<111>')
        burgers_description = orient_name
        if debug:
            logger.debug("Burgers orientation: %s %s", orient_name, burgers_vector)
    # Normalize Burgers vector
    burgers_vector = burgers_vector / np.linalg.norm(burgers_vector)
    
    if debug:
        logger.debug("Segment character analysis using Burgers vector %s: %s", burgers_description, burgers_vector)
    
    segment_characters = []
    total_edge_length = 0
    total_screw_length = 0
    
    # Analyze each consecutive point pair (real loop segments)
    n_points = len(points)
    for i in range(n_points):  # Include all segments including the last one
        segment_start = points[i]
        segment_end = points[(i + 1) % n_points]  # Wrap around to close the loop
            
        # Calculate segment properties
        segment_vector = segment_end - segment_start
        segment_length = np.linalg.norm(segment_vector)
        
        if segment_length > 0:
            tangent = segment_vector / segment_length
            
            # Character analysis: angle between segment tangent and Burgers vector
            # cos(θ) = (b · ξ) / |b|  (both are already normalized)
            dot_product = np.clip(np.dot(tangent, burgers_vector), -1.0, 1.0)
            angle_to_burgers = np.arccos(abs(dot_product))  # θ (use abs for direction independence)
            
            # Edge/screw fractions using sin² and cos² (naturally sum to 100%)
            # Screw fraction = cos²(θ), Edge fraction = sin²(θ) 
            # This ensures edge_fraction + screw_fraction = sin²(θ) + cos²(θ) = 1
            cos_theta = np.cos(angle_to_burgers)
            sin_theta = np.sin(angle_to_burgers)
            screw_fraction = float(np.sum(cos_theta * cos_theta))  # cos²(θ)
            edge_fraction = float(np.sum(sin_theta * sin_theta))   # sin²(θ)
            
            # Classification thresholds (common convention: 0.8)
            # |cos θ| > 0.8 → screw-like, |sin θ| > 0.8 → edge-like  
            character_type = 'screw' if screw_fraction > 0.8 else ('edge' if edge_fraction > 0.8 else 'mixed')
            
            segment_characters.append({
                'segment_index': i,
                'start_point': segment_start.tolist(),
                'end_point': segment_end.tolist(),
                'tangent': tangent.tolist(),
                'burgers_vector': burgers_vector.tolist(),
                'length': segment_length,
                'edge_fraction': edge_fraction,
                'screw_fraction': screw_fraction,
                'angle_to_burgers_deg': np.degrees(angle_to_burgers),
                'character': character_type
            })
            
            if debug:
                logger.debug(
                    "Segment %d: start=(%.3f,%.3f,%.3f) end=(%.3f,%.3f,%.3f) "
                    "tangent=(%.3f,%.3f,%.3f) θ=%.1f° character=%s",
                    i, *segment_start, *segment_end, *tangent,
                    np.degrees(angle_to_burgers), character_type
                )
            
            total_edge_length += edge_fraction * segment_length
            total_screw_length += screw_fraction * segment_length
    
    total_length = sum(seg['length'] for seg in segment_characters)
    
    if total_length == 0:
        return None
    
    # Calculate overall character (now naturally sum to 1 due to sin² + cos² = 1)
    overall_edge_fraction = total_edge_length / total_length
    overall_screw_fraction = total_screw_length / total_length
    
    # Count segment types
    edge_segments = sum(1 for seg in segment_characters if seg['character'] == 'edge')
    screw_segments = sum(1 for seg in segment_characters if seg['character'] == 'screw')
    mixed_segments = sum(1 for seg in segment_characters if seg['character'] == 'mixed')
    
    return {
        'segments': segment_characters,
        # Fractions (naturally sum to 1.0 due to sin² + cos² = 1)
        'overall_edge_fraction': overall_edge_fraction,
        'overall_screw_fraction': overall_screw_fraction,
        'overall_character': 'screw' if overall_screw_fraction > 0.8 else (
            'edge' if overall_edge_fraction > 0.8 else 'mixed'
        ),
        'total_length': total_length,
        'n_segments_total': len(segment_characters),
        'segment_distribution': {
            'edge': edge_segments,
            'screw': screw_segments,
            'mixed': mixed_segments
        }
    }



def _fit_full_hcp_rim(cascade, lp, members):
    """Replace a planar reference by a spatially corroborated single-valued row surface."""
    from .hcp_rim import fit_rim_surface
    if (len(members) < 24 or lp.get('composite') or lp.get('composite_child')
            or lp.get('loop_type') != 'interstitial'
            or lp.get('burgers_type') not in ('1/3<11-20>', '<0001>', '1/3<11-23>')):
        return
    direction = tuple(int(i) for i in lp['orient_full'])
    opposite = tuple(-i for i in direction)
    aligned = [l for l in members if tuple(l.get('forceAlign', {}).get('type4_canonical', ()))
               in (direction, opposite)]
    if len(aligned) < .90 * len(members):
        return
    points = np.asarray(lp['points'], float)
    origins = np.asarray([l['eq'].r for l in aligned], float)
    ends = np.asarray([l['eq'].r2 for l in aligned], float)
    box = np.asarray(cascade['box'][:3], float)
    active = box > 0
    delta = ends - origins
    delta[:, active] -= box[active]*np.rint(delta[:, active]/box[active])
    anchors = origins + .5*delta
    anchors[:, active] -= box[active]*np.rint((anchors-points[0])[:, active]/box[active])
    a = float(cascade['lat_param'])
    fit = fit_rim_surface(points, anchors, lp['projection']['normal'], a)
    if fit is None:
        return
    curved, normals, evidence = fit
    character = analyze_loop_segment_character(curved, lp['projection'], members, orient_full=direction)
    if not character:
        return
    from .habit_plane import match_to_crystallographic_plane
    from scipy.spatial.distance import pdist
    for seg, normal in zip(character['segments'], normals):
        plane, confidence, deviation = match_to_crystallographic_plane(normal, 'hcp', cascade['lat_c']/a)
        local = dict(normal=normal.tolist(), angle_deviation_deg=float(deviation))
        if confidence in ('high', 'medium'):
            local.update(family=plane['family'], variant=tuple(int(i) for i in plane['specific_indices']))
        seg['local_habit_plane'] = local
    lp['points'] = curved.tolist()
    lp['length'] = float(np.linalg.norm(np.diff(curved, axis=0), axis=1).sum())
    lp['max_diameter'] = float(pdist(curved[:-1]).max())
    character['n_segments_analyzed'] = character.pop('n_segments_total')
    lp['character_analysis'] = character
    lp['rim_surface'] = evidence
    if 'habit_plane' in lp:
        lp['habit_plane']['scope'] = 'reference footprint'
    lp['projection']['scope'] = 'reference footprint'


def _member_order(members):
    """Distinct component orientations in a stable order. HCP names are strings, whose set order
    follows the per-process hash seed, so they are sorted; cubic members (ints) keep the set order
    they always had (stable for ints), leaving FCC and BCC labels unchanged."""
    distinct = set(members)
    return sorted(distinct) if all(isinstance(x, str) for x in distinct) else distinct


# A plane more than 60 degrees from normal to b holds the rows edge on: the area per row, Omega / |b.n|, then
# follows the scatter of a few row heights and not the footprint.
ROW_CONTOUR_MIN_COS = 0.5
# Translations that add or remove one whole atom in each row they carry: lattice vectors, the Frank vector on
# its own plane and the HCP <a>. A Shockley or stair-rod vector moves or shares atoms and counts no rows.
ROW_FAMILIES = {'bcc': ('1/2<111>', '<100>', '<110>'), 'fcc': ('1/2<110>', '1/3<111>'), 'hcp': ('1/3<11-20>',)}


def _row_rim(lines, extra_points, cascade, orient_full, burgers_info, normal, centre, box):
    """Row-closed contour of a loop of known translation b on its plane, or None.

    The rows are carried along b onto the plane. A platelet whose vector is one of two with the same
    normal part (FCC <100> dumbbells on {111}) has a known b.n, which is all the area needs.
    -> (closed 3D points, area, info)."""
    from .lines_misc import get_current_crystal_physics
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    a = float(cascade['lat_param'])
    structure = get_structure(cascade)
    cp = get_current_crystal_physics(cascade)
    # A relaxed HCP c or c+a loop is read in pieces whose lines do not each stand for one atom of the parent.
    counted = burgers_info.get('burgers_method') == 'matter_balance'
    if cp is None or not (counted or burgers_info.get('burgers_type') in ROW_FAMILIES.get(structure, ())):
        return None
    along = np.asarray(cp.direction_to_cartesian(orient_full, normalize=True), float)
    magnitude = burgers_info.get('burgers_magnitude')
    if burgers_info.get('burgers_method') == 'matter_balance':
        along, normal_part = n, a / np.sqrt(3.0)
    elif magnitude:
        normal_part = float(magnitude) * abs(float(along @ n))
    else:
        return None
    if abs(float(along @ n)) < ROW_CONTOUR_MIN_COS:
        return None
    if structure == 'hcp':
        volume = np.sqrt(3.0) / 4.0 * a * a * float(cascade['lat_c'])
    else:
        volume = a ** 3 / (4.0 if structure == 'fcc' else 2.0)
    points = np.array([ln['eq'].points()[0].r for ln in lines], float)
    if box is not None:
        points = _minimum_span_unwrap(points, box)
        size = np.asarray(box, float)
        active = size > 0
        shift = np.zeros(3)
        shift[active] = size[active] * np.rint((points.mean(axis=0) - centre)[active] / size[active])
        points = points - shift
    if len(extra_points):
        points = np.vstack([points, extra_points])
    points = points - np.outer((points - centre) @ n / float(along @ n), along)
    first = np.linalg.svd(n[None])[2][1:]
    fit = row_closed_contour((points - centre) @ first.T, volume / normal_part)
    if fit is None:
        return None
    outline, area, info = fit
    return np.asarray(centre) + outline @ first, area, info


def process_hull_and_loops(cid, comp_obj, compBorderLines, nn1, isHullArea, cascade, hulls, loops, orient,
                          orient_full, alpha_value=0.01, inflation_factor=-0.2, is_significant=None,
                          loop_index=None,  # NEW: Sequential loop index (0, 1, 2...)
                          loop_type="interstitial",
                          line_source="triad",
                          component_size=None,
                          comp_label=None,
                          n_sia=None,
                          debug_plot=False,
                          calculate_habit_plane_analysis=True, use_habit_plane_loops=True, debug_habit_plane=False,
                          border_selection=None, contour_source_lines=None, habit_plane_override=None,
                          mid_height_points=None):
    """
    Process hull and loops for a component, using Alpha Shape (concave) if alpha_value is provided,
    otherwise falling back to Convex Hull. Now includes habit plane analysis.
    
    Args:
        cid: Cluster ID
        comp_obj: Component object
        compBorderLines: Border lines of the component
        nn1: Nearest neighbor distance
        isHullArea: Whether to compute hull area
        cascade: Cascade data
        hulls: Dictionary of hulls (output)
        loops: Dictionary of loops (output)
        orient: Orientation of the component 0, 1, 2, 3
        orient_full: Orientation with tuple such as (0,0,1) (0 1 0) etc.
        alpha_value: The alpha parameter for alphashape
        inflation_factor: Factor for loop inflation
        is_significant: Whether the component is significant
        loop_type: Loop category label ("interstitial" or "vacancy")
        line_source: Primary line source used for loop construction
        component_size: Defect count represented by this connected component
        comp_label: Component label for SAMUH/loop linkage
        n_sia: True defect count for this loop component
        debug_plot: Whether to show debug plots
        calculate_habit_plane_analysis: Whether to perform habit plane analysis
    """
    if not isHullArea or len(compBorderLines) < 3:
        return

    # Set default loop_index
    if loop_index is None:
        loop_index = 0
    logger.debug("Loop index: %d", loop_index)

    # Extract coordinate indices from comp_obj
    # comp_obj can be either:
    # - Standard method: [isMain, label, line_indices, direction_dict]
    # - Fast method: compLines (list of line dictionaries)

    coord_indices_set = set()

    # Detect which type of comp_obj we have
    if isinstance(comp_obj, list) and len(comp_obj) >= 3:
        # Check if it's a standard method component object
        if isinstance(comp_obj[0], (bool, np.bool_)):
            # Standard method: comp_obj[2] contains line indices
            # Use compBorderLines which are already the line objects
            for ln in compBorderLines:
                if 'mainPoints' in ln:
                    # mainPoints format: [(distance, coord_local_idx), ...]
                    for point_tuple in ln['mainPoints']:
                        coord_indices_set.add(point_tuple[1])
        else:
            # Fast method: comp_obj is compLines
            for ln in comp_obj:
                mnPoints = ln.get('mainPoints', ln.get('points', None))
                if mnPoints:
                    # Check if it's tuples (mainPoints) or direct indices (points)
                    if mnPoints and isinstance(mnPoints[0], tuple):
                        coord_indices_set.update([x[1] for x in mnPoints])
                    else:
                        coord_indices_set.update(mnPoints)

    # Convert to sorted list for consistency
    coord_indices = sorted(list(coord_indices_set))

    # Get cluster's coordinate list to convert local to global indices
    clusterLi = cascade['clusters'].get(cid, cascade.get('clusters', {}).get(str(cid), []))

    # Convert local cluster indices to global cascade indices
    global_coord_indices = [clusterLi[idx] for idx in coord_indices if idx < len(clusterLi)]

    if True:
        # Get box size for PBC handling
        box_size = cascade.get('box', [0, 0, 0])
        use_pbc = np.any(np.array(box_size) > 0)

        # Perform habit plane analysis if requested
        habit_plane_data = None
        
        if habit_plane_override is not None:
            # Habit plane fixed by the caller (composite of two caps: the mid-plane).
            habit_plane_data = habit_plane_override
        elif calculate_habit_plane_analysis and use_habit_plane_loops:
            logger.debug("Calculating habit plane for cluster %s", cid)
            # HCP interstitial loops: the surviving interstitials of the whole component join the fit
            # (HCP_SURVIVOR_WEIGHT); other structures and vacancy loops fit the line sites alone.
            _surv_pts, _surv_w = None, 0.0
            if get_structure(cascade) == 'hcp' and loop_type == 'interstitial' and HCP_SURVIVOR_WEIGHT > 0:
                _surv_pts = _line_survivors(contour_source_lines or compBorderLines, cascade, cid)[0]
                _surv_w = HCP_SURVIVOR_WEIGHT
            habit_plane_analysis = analyze_loop_with_habit_plane(
                cid, compBorderLines, cascade, debug=debug_habit_plane, burgers_orient=orient_full,
                survivor_points=_surv_pts, survivor_weight=_surv_w,
            )
            if habit_plane_analysis:
                habit_plane_data = habit_plane_analysis['habit_plane']
                if debug_habit_plane:
                    logger.debug(
                        "Habit plane for cluster %s: family=%s, confidence=%s, deviation=%.1f°",
                        cid,
                        habit_plane_data.get('crystal_plane', {}).get('family', 'N/A'),
                        habit_plane_data.get('confidence', 'N/A'),
                        habit_plane_data.get('angle_deviation', 0.0),
                    )
            else:
                logger.debug("Habit plane analysis failed for cluster %s, falling back to default projection", cid)
        elif calculate_habit_plane_analysis and not use_habit_plane_loops:
            if debug_habit_plane:
                logger.debug("Habit plane processing disabled for cluster %s (use_habit_plane_loops=False)", cid)
            habit_plane_data = None

        # Extract 3D points from border lines
        pointsArLines = np.array([ln['eq'].points()[0].r for ln in compBorderLines])
        if len(pointsArLines) < 3:
            return

        # Unwrap coordinates for periodic boundary conditions if applicable
        if use_pbc:
            # Border lines are not ordered around the curve. Sequential
            # minimum images can cut a wide loop a second time even after
            # the complete cluster has been correctly unwrapped.
            pointsArLines = _minimum_span_unwrap(pointsArLines, box_size)

        # Define the projection plane
        projection_source = 'approximate'
        projection_reason = 'no_habit_plane'
        accept_habit = False
        
        if habit_plane_data:
            if habit_plane_data.get('confidence') in ['high', 'medium', 'low']:
                accept_habit = True
            if debug_habit_plane:
                logger.debug(f"    [DEBUG] Drawing with habit plane, confidence: {habit_plane_data.get('confidence')}")
        else:
            if debug_habit_plane:
                logger.debug(f"    [DEBUG] Not drawing with habit plane (no data)")
        
        if accept_habit:
            # Use the calculated habit plane for projection
            plane_normal = habit_plane_data['normal']
            planePoint = Point(habit_plane_data['center'])
            projection_source = 'habit_plane'
            projection_reason = f"confidence={habit_plane_data['confidence']}"
            logger.info(f"    Projection: habit {habit_plane_data['crystal_plane']['family']} [{projection_reason}]")
        else:
            # Fall back to the original method
            planePoint = Point(np.mean(pointsArLines, axis=0))
            if not isinstance(compBorderLines[0].get('forceAlign', {}).get('eq'), Line):
                logger.warning(f"Warning: cid {cid} - compBorderLines[0]['forceAlign']['eq'] is not a valid Line object.")
                return
            plane_normal = compBorderLines[0]['forceAlign']['eq'].t
            if habit_plane_data:
                projection_reason = f"habit plane confidence too low ({habit_plane_data.get('confidence','unknown')}, dev={habit_plane_data.get('angle_deviation', float('nan')):.1f}°)"
                fam = habit_plane_data.get('crystal_plane',{}).get('family','N/A')
                logger.info(f"    Projection: approximate (fallback from habit {fam}; {projection_reason})")
            else:
                logger.info(f"    Projection: approximate (habit plane not available)")

        # HCP non-basal objects: the plane lies midway between the two member
        # sheets (two-means of member heights; one thin sheet gives its own
        # height), not at the centroid of the rim lines, which sits low on a cap.
        if mid_height_points is not None and len(mid_height_points) >= 4 and accept_habit:
            from .composite_caps import _two_means_split
            _n = np.asarray(plane_normal, float) / np.linalg.norm(plane_normal)
            _Pm = np.asarray(mid_height_points, float)
            if use_pbc:
                _bx = np.asarray(box_size, float)
                _act = _bx > 0
                _Pm = _Pm.copy()
                _Pm[:, _act] -= _bx[_act] * np.round((_Pm[:, _act] - planePoint.r[_act]) / _bx[_act])
            _h = (_Pm - planePoint.r) @ _n
            _side = _two_means_split(_h)
            if _side.any() and (~_side).any():
                _sd = np.sqrt(0.5 * (_h[_side].var() + _h[~_side].var())) + 1e-9
                if abs(_h[_side].mean() - _h[~_side].mean()) / _sd >= TWO_SHEET_FISHER:
                    _mid, _how = 0.5 * (_h[_side].mean() + _h[~_side].mean()), 'two sheets mid-height'
                else:   # one (possibly rough) sheet: its median height
                    _mid, _how = float(np.median(_h)), 'sheet median height'
                planePoint = Point(planePoint.r + _mid * _n)
                projection_reason += f'; centre moved {_mid:+.2f} A to the {_how}'
        # Create the projection plane
        planeLine = Line(planePoint, Point(planePoint.r + plane_normal))
        normalPlane = Plane(planeLine, planePoint)

        # HCP interstitial loops drawn in their fitted plane: surviving interstitials left outside the cluster
        # that continue the sheet join the contour points (the cluster table and coord_indices are unchanged).
        _adopted_rows, _adopted_pts = [], np.empty((0, 3))
        if (get_structure(cascade) == 'hcp' and loop_type == 'interstitial' and habit_plane_override is None
                and projection_source == 'habit_plane'):
            _owned = {int(i) for _lst in loops.values() for _lp in _lst
                      for i in (_lp.get('adopted_sia') or {}).get('coord_indices', ())}   # one contour per atom
            _adopted_rows, _adopted_pts = _adopt_sheet_survivors(
                cascade, cid, global_coord_indices, plane_normal, planePoint.r, box_size if use_pbc else None,
                exclude=_owned)
            if len(_adopted_rows):
                pointsArLines = np.vstack([pointsArLines, _adopted_pts])

        # Project 3D points to 2D
        points2d = project_onto_plane(pointsArLines, plane_normal, planePoint.r)
        if points2d is None or len(points2d) < 3:
            return

        current_hull_vertices_3d = None
        hull_area_calculated = 0.0
        contour_checks = {'method': 'convex_hull', 'events': []}
        if border_selection is not None:
            contour_checks['border_selection'] = border_selection

        burgers_info = infer_burgers(comp_lines=compBorderLines, loop_points_coplanar=None,
                                     habit_plane_data=habit_plane_data, orient_full=orient_full,
                                     cascade=cascade, cid=cid)

        # A loop of known translation: every row owns the same area of the plane, so the contour is closed
        # on the number of rows. Other components keep the hull of their rim lines.
        row_rim = None
        if contour_source_lines and habit_plane_override is None:
            row_rim = _row_rim(contour_source_lines, _adopted_pts, cascade, orient_full, burgers_info,
                               plane_normal, planePoint.r, box_size if use_pbc else None)
        if row_rim is not None:
            current_hull_vertices_3d, hull_area_calculated, contour_checks['row_closed'] = row_rim
            contour_checks['method'] = 'row_closed'
            inflation_factor = 0.0

        # Calculate Alpha Shape or Convex Hull (same as before)
        elif alpha_value is not None and alpha_value > 0:
            try:
                alpha_source_points = pointsArLines
                # The rim lines alone lose the interior triangles of a large loop at this alpha (a
                # 10 nm FCC loop kept 27 % of its rim): retry from the whole component when the rim
                # contour is grossly incomplete. BCC keeps its old path.
                if get_structure(cascade) in ('hcp', 'fcc') and contour_source_lines:
                    source_points = np.array([ln['eq'].points()[0].r for ln in contour_source_lines])
                    if use_pbc:
                        source_points = _minimum_span_unwrap(source_points, box_size)
                        box = np.asarray(box_size, dtype=float)
                        shift = np.zeros(3)
                        active = box > 0
                        shift[active] = box[active] * np.rint(
                            (source_points.mean(axis=0)[active] - planePoint.r[active]) / box[active])
                        source_points -= shift
                    if len(_adopted_rows):
                        source_points = np.vstack([source_points, _adopted_pts])
                    alpha_shape_result, repair = component_alpha_shape(
                        points2d, project_onto_plane(source_points, plane_normal, planePoint.r), alpha_value)
                    contour_checks['component_alpha_reconstruction'] = repair
                    if repair['reconstructed_from_component']:
                        alpha_source_points = source_points
                else:
                    alpha_shape_result = stable_alpha_shape(points2d, alpha_value)
                contour_checks['method'] = 'alpha_triangle_union'

                boundary_points_2d_ordered = []
                if isinstance(alpha_shape_result, Polygon) and alpha_shape_result.exterior is not None:
                    boundary_points_2d_ordered = np.array(list(alpha_shape_result.exterior.coords))
                    hull_area_calculated = alpha_shape_result.area
                elif isinstance(alpha_shape_result, MultiPolygon):
                    largest_poly = None
                    max_area = 0
                    for poly_geom in alpha_shape_result.geoms:
                        if poly_geom.area > max_area:
                            max_area = poly_geom.area
                            largest_poly = poly_geom
                    if largest_poly and largest_poly.exterior is not None:
                        boundary_points_2d_ordered = np.array(list(largest_poly.exterior.coords))
                        hull_area_calculated = largest_poly.area
                
                if len(boundary_points_2d_ordered) >= 3:
                    alpha_check = contour_consistency(points2d, boundary_points_2d_ordered)
                    contour_checks['alpha'] = alpha_check
                    if 'degenerate_area' in alpha_check['reasons'] or 'invalid_polygon' in alpha_check['reasons']:
                        contour_checks['events'].append('invalid_alpha_hull_convex_fallback')
                        boundary_points_2d_ordered = []

                if len(boundary_points_2d_ordered) >= 3:
                    matching_points = project_onto_plane(alpha_source_points, plane_normal, planePoint.r)
                    kdtree_points2d = KDTree(matching_points)
                    matched_indices = []
                    points_to_match = boundary_points_2d_ordered
                    if np.allclose(boundary_points_2d_ordered[0], boundary_points_2d_ordered[-1]):
                        points_to_match = boundary_points_2d_ordered[:-1]

                    for pt_2d_boundary in points_to_match:
                        dist, idx = kdtree_points2d.query(pt_2d_boundary)
                        matched_indices.append(idx)
                    
                    unique_indices_ordered_set = set()
                    final_ordered_indices = []
                    for idx in matched_indices:
                        if idx not in unique_indices_ordered_set:
                            final_ordered_indices.append(idx)
                            unique_indices_ordered_set.add(idx)
                    
                    if len(final_ordered_indices) >= 3:
                        current_hull_vertices_3d = alpha_source_points[final_ordered_indices]

            except Exception as e_alpha:
                contour_checks['events'].append('alpha_exception_convex_fallback')
                logger.error(f"Alpha shape calculation failed for cid {cid}: {e_alpha}. Falling back to Convex Hull.")

        # Fallback to Convex Hull
        if current_hull_vertices_3d is None:
            contour_checks['method'] = 'convex_hull'
            from scipy.spatial import ConvexHull
            if len(points2d) < 3:
                logger.info(f"Not enough points ({len(points2d)}) for Convex Hull for cid {cid}. Skipping hull.")
                return
            try:
                hull = ConvexHull(points2d)
                if len(hull.vertices) < 3:
                    logger.info(f"Convex hull resulted in < 3 vertices for cid {cid}. Skipping hull.")
                    return
                current_hull_vertices_3d = pointsArLines[hull.vertices]
                hull_area_calculated = hull.volume
                    
            except Exception as e_convex:
                logger.error(f"Convex hull calculation failed for cid {cid}: {e_convex}. Skipping hull.")
                return

        if current_hull_vertices_3d is None or len(current_hull_vertices_3d) < 3:
            logger.info(f"No valid hull vertices obtained for cid {cid}. Skipping loop generation.")
            return

        contour_checks['before_offset'] = contour_consistency(
            points2d, project_onto_plane(current_hull_vertices_3d, plane_normal, planePoint.r))

        # Re-project the selected 3D hull vertices onto the plane
        loop_points_3d_coplanar = list(map(
            lambda pt_3d: Point(pt_3d).projected_on(normalPlane).r,
            current_hull_vertices_3d
        ))

        loop_points_3d_coplanar = [list(p) for p in loop_points_3d_coplanar]

        # Ensure the loop is closed
        if len(loop_points_3d_coplanar) >= 1:
            if not np.allclose(loop_points_3d_coplanar[0], loop_points_3d_coplanar[-1]):
                loop_points_3d_coplanar.append(list(loop_points_3d_coplanar[0]))

        if cid not in loops:
            loops[cid] = []

        if len(loop_points_3d_coplanar) >= 3:
            inflated_points = inflate_loop_curve(loop_points_3d_coplanar, plane_normal, inflation_factor)
            loop_points_3d_coplanar = inflated_points
            # length, area and diameter all belong to the reported contour
            hull_area_calculated = enclosed_area(loop_points_3d_coplanar, plane_normal)
        hulls.setdefault(cid, []).append(hull_area_calculated)

        contour_checks['after_offset'] = contour_consistency(
            points2d, project_onto_plane(np.asarray(loop_points_3d_coplanar), plane_normal, planePoint.r),
            offset=inflation_factor)
        # Also compare to the complete component, so a bad border selection
        # cannot make a small contour look self-consistent.
        if global_coord_indices:
            component_points = np.asarray([cascade['coords'][i][:3] for i in global_coord_indices])
            if use_pbc:
                box = np.asarray(box_size, dtype=float)
                for dim in range(3):
                    if box[dim] > 0:
                        component_points[:, dim] -= box[dim] * np.round(
                            (component_points[:, dim] - planePoint.r[dim]) / box[dim])
            contour_checks['component'] = contour_consistency(
                project_onto_plane(component_points, plane_normal, planePoint.r),
                project_onto_plane(np.asarray(loop_points_3d_coplanar), plane_normal, planePoint.r),
                offset=inflation_factor)
        contour_checks['status'] = 'warning' if (contour_checks['events'] or any(
            value.get('status') == 'warning' for value in contour_checks.values() if isinstance(value, dict)
        )) else 'ok'
        if contour_checks['status'] == 'warning':
            logger.warning('Contour/source mismatch for cluster %s component %s: %s',
                           cid, comp_label, contour_checks)
            
        # Calculate loop length
        loop_length = 0
        if len(loop_points_3d_coplanar) > 1:
            points = np.array(loop_points_3d_coplanar)
            diffs = np.diff(points, axis=0, append=points[0:1])
            loop_length = np.sum(np.sqrt(np.sum(diffs**2, axis=1)))

        # Calculate character analysis of actual loop segments
        loop_segment_analysis = None
        if burgers_info.get('burgers_type') != 'undetermined' and habit_plane_data and len(loop_points_3d_coplanar) >= 3:
            loop_segment_analysis = analyze_loop_segment_character(
                loop_points_3d_coplanar, habit_plane_data, comp_obj, orient, orient_full, debug=debug_habit_plane
            )

        # Determine significance
        if is_significant is None:
            if isinstance(comp_obj, list) and len(comp_obj) > 0:
                is_significant = comp_obj[0]
            else:
                is_significant = len(compBorderLines) >= 10

        # Note: spatially-disjoint bunches merged by the collinear line grouping
        # are separated UP FRONT by _split_lines_by_contiguity (see the callers in
        # bhransha_vivechan), so every component reaching here is already one
        # connected loop — no post-hoc demotion is needed.

        # Calculate additional parameters (circular properties and max diameter)
        circular_radius = np.sqrt(hull_area_calculated / np.pi)
        circular_diameter = 2 * circular_radius
        circular_length = 2 * np.pi * circular_radius
        
        max_diameter = 0.0
        if len(current_hull_vertices_3d) >= 2:
            for i in range(len(current_hull_vertices_3d)):
                for j in range(i + 1, len(current_hull_vertices_3d)):
                    dist = np.linalg.norm(current_hull_vertices_3d[i] - current_hull_vertices_3d[j])
                    if dist > max_diameter:
                        max_diameter = dist
        
        # Prepare loop data
        loop_data = {
            'loop_index': loop_index,                  # NEW: Sequential index
            'coord_indices': global_coord_indices,     # NEW: Global coordinate indices
            'points': loop_points_3d_coplanar,
            'orient': orient,
            'orient_full': orient_full,
            'length': loop_length,
            'is_significant': is_significant,
            'loop_type': loop_type,
            'line_source': line_source,
            'component_size': component_size,
            'comp_label': comp_label,
            'n_sia': n_sia,
            'hull_area': hull_area_calculated,
            'circular_length': circular_length,
            'circular_diameter': circular_diameter,
            'max_diameter': max_diameter
        }
        loop_data['contour_diagnostics'] = contour_checks
        if len(_adopted_rows):
            loop_data['adopted_sia'] = {'coord_indices': _adopted_rows, 'reach': HCP_ADOPT_REACH_A * float(cascade['lat_param']),
                                        'height': HCP_ADOPT_HEIGHT_C * float(cascade.get('lat_c') or 0.0)}

        if burgers_info:
            for key in ('burgers_type', 'burgers_coeff', 'burgers_magnitude', 'burgers_confidence',
                        'burgers_method', 'burgers_candidates', 'burgers_note', 'line_axis_indices'):
                if key in burgers_info:
                    loop_data[key] = burgers_info[key]
            if burgers_info.get('burgers_dissociated'):
                loop_data['burgers_dissociated'] = True
                loop_data['burgers_partials'] = burgers_info.get('burgers_partials', [])
                loop_data['burgers_fallback_type'] = burgers_info.get('burgers_fallback_type')

        # Record projection plane source for clarity/debugging
        loop_data['projection'] = {
            'source': projection_source,
            'reason': projection_reason,
            'normal': plane_normal.tolist() if hasattr(plane_normal, 'tolist') else list(plane_normal),
            'center': planePoint.r.tolist() if hasattr(planePoint.r, 'tolist') else list(planePoint.r)
        }
        
        # Add habit plane analysis results if available
        if habit_plane_data:
            loop_data['habit_plane'] = {
                'indices': habit_plane_data['plane_indices'],
                'family': habit_plane_data['crystal_plane']['family'],
                'type': habit_plane_data['crystal_plane']['type'],
                'confidence': habit_plane_data['confidence'],
                'angle_deviation': habit_plane_data['angle_deviation'],
                'rms_fit_error': habit_plane_data['rms_distance']
            }
            # HCP: 'indices' names the family; the matched plane of that family is recorded beside it.
            _variant = (habit_plane_data.get('crystal_plane') or {}).get('specific_indices')
            if get_structure(cascade) == 'hcp' and _variant is not None and len(_variant) == 4:
                loop_data['habit_plane']['variant'] = tuple(int(x) for x in _variant)
        
        # Add segment character analysis if available
        if loop_segment_analysis:
            loop_data['character_analysis'] = {
                'overall_edge_fraction': loop_segment_analysis['overall_edge_fraction'],
                'overall_screw_fraction': loop_segment_analysis['overall_screw_fraction'],
                'overall_character': loop_segment_analysis['overall_character'],
                'n_segments_analyzed': loop_segment_analysis['n_segments_total'],
                'segment_distribution': loop_segment_analysis['segment_distribution'],
                'segments': loop_segment_analysis['segments']  # Include the actual segment data
            }
            
            # Add debug output for character analysis
            if debug_habit_plane:
                char_data = loop_data['character_analysis']
                logger.info(f"  Character: {char_data['overall_character']} " +
                      f"(edge: {char_data['overall_edge_fraction']:.1%}, " +
                      f"screw: {char_data['overall_screw_fraction']:.1%}); " +
                      f"segments: edge={char_data['segment_distribution']['edge']}, " +
                      f"screw={char_data['segment_distribution']['screw']}, " +
                      f"mixed={char_data['segment_distribution']['mixed']} " +
                      f"(n={char_data['n_segments_analyzed']})")
                
        loops[cid].append(loop_data)
        
        # Debug output
        # Keep debug concise; detailed loop summary is printed in analyze_loop_with_habit_plane
        
    try:
        pass
    except Exception as e:
        points2d_len_str = str(len(points2d)) if 'points2d' in locals() and hasattr(points2d, '__len__') else 'unknown'
        logger.error(f"Error in process_hull_and_loops for cid {cid}: {e}, points2d length: {points2d_len_str}")

def analyze_loop_lengths(cascade):
    """
    Analyze loop lengths and return statistics.
    
    Args:
        cascade: Cascade data with loop_lengths information
        
    Returns:
        Dictionary of statistics
    """
    def _init_stats():
        return {
            'total_loops': 0,
            'significant_loops': 0,
            'non_significant_loops': 0,
            'total_length': 0.0,
            'significant_length': 0.0,
            'non_significant_length': 0.0,
            'average_length': 0.0,
            'average_significant_length': 0.0,
            'average_non_significant_length': 0.0,
            'min_length': float('inf'),
            'max_length': 0.0,
            'average_circular_length': 0.0,
            'average_circular_diameter': 0.0,
            'average_max_diameter': 0.0,
            'average_hull_area': 0.0,
            'by_cluster': {}
        }

    def _update_from_loops(target, loop_list):
        significant_loops = [loop for loop in loop_list if loop.get('is_significant', True)]
        non_significant_loops = [loop for loop in loop_list if not loop.get('is_significant', True)]
        all_lengths = [loop.get('length', 0.0) for loop in loop_list]
        significant_lengths = [loop.get('length', 0.0) for loop in significant_loops]
        non_significant_lengths = [loop.get('length', 0.0) for loop in non_significant_loops]
        circular_lengths = [loop.get('circular_length', 0.0) for loop in loop_list]
        circular_diameters = [loop.get('circular_diameter', 0.0) for loop in loop_list]
        max_diameters = [loop.get('max_diameter', 0.0) for loop in loop_list]
        hull_areas = [loop.get('hull_area', 0.0) for loop in loop_list]

        target['total_loops'] += len(loop_list)
        target['significant_loops'] += len(significant_loops)
        target['non_significant_loops'] += len(non_significant_loops)
        target['total_length'] += sum(all_lengths)
        target['significant_length'] += sum(significant_lengths)
        target['non_significant_length'] += sum(non_significant_lengths)
        if all_lengths:
            target['min_length'] = min(target['min_length'], min(all_lengths))
            target['max_length'] = max(target['max_length'], max(all_lengths))
        target['average_circular_length'] += sum(circular_lengths)
        target['average_circular_diameter'] += sum(circular_diameters)
        target['average_max_diameter'] += sum(max_diameters)
        target['average_hull_area'] += sum(hull_areas)

    def _finalize(target):
        if target['total_loops'] > 0:
            target['average_length'] = target['total_length'] / target['total_loops']
            target['average_circular_length'] = target['average_circular_length'] / target['total_loops']
            target['average_circular_diameter'] = target['average_circular_diameter'] / target['total_loops']
            target['average_max_diameter'] = target['average_max_diameter'] / target['total_loops']
            target['average_hull_area'] = target['average_hull_area'] / target['total_loops']
        else:
            target['min_length'] = 0.0
        if target['significant_loops'] > 0:
            target['average_significant_length'] = target['significant_length'] / target['significant_loops']
        if target['non_significant_loops'] > 0:
            target['average_non_significant_length'] = target['non_significant_length'] / target['non_significant_loops']
        if target['min_length'] == float('inf'):
            target['min_length'] = 0.0

    stats = _init_stats()
    stats['by_type'] = {
        'interstitial': _init_stats(),
        'vacancy': _init_stats(),
    }

    if 'loops' not in cascade:
        return stats

    for cid, loops in cascade['loops'].items():
        cluster_stats = {
            'all': _init_stats(),
            'interstitial': _init_stats(),
            'vacancy': _init_stats(),
        }
        for loop in loops:
            if loop.get('composite_child') or loop.get('hcp_composite_role') == 'member':
                # a child segment of a composite: counted under its parent, not as a loop
                stats['composite_children'] = stats.get('composite_children', 0) + 1
                continue
            loop_type = loop.get('loop_type', 'interstitial')
            if loop_type not in ('interstitial', 'vacancy'):
                loop_type = 'interstitial'
            _update_from_loops(cluster_stats['all'], [loop])
            _update_from_loops(cluster_stats[loop_type], [loop])
            _update_from_loops(stats['by_type'][loop_type], [loop])
            _update_from_loops(stats, [loop])

        _finalize(cluster_stats['all'])
        _finalize(cluster_stats['interstitial'])
        _finalize(cluster_stats['vacancy'])
        stats['by_cluster'][cid] = {
            **cluster_stats['all'],
            'by_type': {
                'interstitial': cluster_stats['interstitial'],
                'vacancy': cluster_stats['vacancy'],
            }
        }

    _finalize(stats['by_type']['interstitial'])
    _finalize(stats['by_type']['vacancy'])
    _finalize(stats)
    return stats

def prune_lines_by_larger_loops(compLines, compBorderLines, cid, loops_dict, loop_type, plane_dist_tol=4.0):
    """
    Remove lines from compLines and compBorderLines that fall completely inside
    any already-processed larger loop of the same type.
    """
    if not loops_dict.get(cid):
        return compLines, compBorderLines
        
    from shapely.geometry import Polygon, Point as ShapelyPoint
    from .utils import project_onto_plane
    
    larger_loops = [l for l in loops_dict[cid] if l.get('loop_type') == loop_type]
    if not larger_loops:
        return compLines, compBorderLines
        
    def _hcp_basal(line):
        # HCP only: basal <a> vs non-basal (c, c+a, half-step) Burgers family.
        fa = line.get('forceAlign', {})
        return None if fa.get('structure') != 'hcp' else fa.get('burgers_family') == '<a>'

    def is_line_contained(line):
        line_center = line.get('forceAlign', {}).get('eq', line.get('eq')).r
        line_basal = _hcp_basal(line)
        for l_loop in larger_loops:
            if line_basal is not None and line_basal != (l_loop.get('burgers_type') == '1/3<11-20>'):
                # A line of the other Burgers family is a different defect,
                # not part of this loop: never pruned by it (HCP only).
                continue
            proj = l_loop.get('projection', {})
            if 'normal' not in proj or 'center' not in proj:
                continue
            normal = np.array(proj['normal'])
            center = np.array(proj['center'])
            
            dist_to_plane = abs(np.dot(line_center - center, normal))
            if dist_to_plane > plane_dist_tol:
                continue
                
            pt_2d = project_onto_plane(np.array([line_center]), normal, center)[0]
            kept_2d = project_onto_plane(np.array(l_loop['points']), normal, center)
            if len(kept_2d) < 3:
                continue
                
            poly = Polygon(kept_2d)
            if not poly.is_valid:
                poly = poly.buffer(0)
            
            # Buffer by 1.5 Angstroms to catch lines that are right on the edge/perimeter
            # of the larger loop, ensuring we trim overlaps aggressively.
            poly = poly.buffer(1.5)
            
            if poly.contains(ShapelyPoint(pt_2d)):
                return True
        return False

    new_compLines = [ln for ln in compLines if not is_line_contained(ln)]
    new_compBorderLines = [ln for ln in compBorderLines if not is_line_contained(ln)]
    
    if len(compLines) != len(new_compLines):
        logger.info(f"Partial filtering for cid {cid}: removed {len(compLines) - len(new_compLines)} contained lines.")
        
    return new_compLines, new_compBorderLines

def filter_contained_loops(cluster_loops, plane_dist_tol=4.0, overlap_threshold=0.7):
    """
    Remove smaller loops that are spatially contained within larger loops.
    """
    if not cluster_loops or len(cluster_loops) < 2:
        return cluster_loops
        
    from shapely.geometry import Polygon, Point as ShapelyPoint
    from .utils import project_onto_plane
    
    # Sort loops by hull area descending
    sorted_loops = sorted(cluster_loops, key=lambda x: x.get('hull_area', 0), reverse=True)
    kept_loops = []
    
    for i, loop in enumerate(sorted_loops):
        is_contained = False
        loop_points = np.array(loop['points'])
        
        for kept_loop in kept_loops:
            # Only consider containment for the same loop type (SIA in SIA, Vac in Vac)
            if loop.get('loop_type') != kept_loop.get('loop_type'):
                continue
                
            proj = kept_loop.get('projection', {})
            if 'normal' not in proj or 'center' not in proj:
                continue
                
            normal = np.array(proj['normal'])
            center = np.array(proj['center'])
            
            # Check average distance of loop points to the kept_loop's plane
            vectors = loop_points - center
            dists_to_plane = np.abs(np.dot(vectors, normal))
            if np.mean(dists_to_plane) > plane_dist_tol:
                continue # Too far from the plane
                
            # Project both to the kept_loop's 2D plane
            kept_2d = project_onto_plane(np.array(kept_loop['points']), normal, center)
            loop_2d = project_onto_plane(loop_points, normal, center)
            
            if len(kept_2d) < 3 or len(loop_2d) < 3:
                continue
                
            poly_large = Polygon(kept_2d)
            if not poly_large.is_valid:
                poly_large = poly_large.buffer(0)
                
            # Expand the polygon slightly to be forgiving about boundary jitter
            poly_large = poly_large.buffer(0.5)
                
            # Check how many points are inside
            points_inside = sum(1 for p in loop_2d if poly_large.contains(ShapelyPoint(p)))
            
            # If a high percentage of points are inside the larger loop's polygon, it's contained
            if points_inside / len(loop_2d) >= overlap_threshold:
                is_contained = True
                logger.info(f"Filtering loop (area={loop.get('hull_area',0):.1f}) as it is contained within larger loop (area={kept_loop.get('hull_area',0):.1f})")
                break
                
        if not is_contained:
            kept_loops.append(loop)
            
    return kept_loops

def order_cluster_members(cascade):
    """List the members of each cluster in an order fixed by their positions relative to the cluster.

    Collinear lines are merged one after another, and near a limit the result depends on which comes first. The order
    of the defects in the file, and hence the position of the box, must not decide that. The atoms and the site of one
    dumbbell or displaced atom stay together. The direction is oblique to every lattice row, so sites do not tie.
    """
    ends = np.asarray(cascade.get('co_defects') or [0])
    box = np.asarray(cascade.get('box', [0, 0, 0]), dtype=float)
    direction = np.array([1.0, 0.6180339887, 0.3247179572])
    for cid, members in cascade['clusters'].items():
        members = np.sort(np.asarray(members, dtype=int))
        if len(members) < 2:
            continue
        x = np.asarray([cascade['coords'][i][:3] for i in members], dtype=float)
        for k in np.flatnonzero(box > 0):  # unwrap about the periodic mean
            centre = np.angle(np.exp(2j * np.pi * x[:, k] / box[k]).mean()) * box[k] / (2 * np.pi)
            x[:, k] -= centre + box[k] * np.round((x[:, k] - centre) / box[k])
        _, first, group = np.unique(np.searchsorted(ends, members, side='right'), return_index=True, return_inverse=True)
        alone = members >= ends[-1]
        key = np.where(alone, x @ direction, (x @ direction)[first][group.ravel()])
        cascade['clusters'][cid] = members[np.lexsort((members, key))].tolist()


def bhransha_vivechan(cascade, method=DEFAULT_METHOD, isPlotData=False, isHullArea=True, min_loops_to_plot=2, max_plots=5, limit=None, low_memory=False, alpha_value=0.001, inflation_factor=-0.2, debug_hull=True, use_habit_plane_loops=True, debug_habit_plane=False, plot_segment_character=False, color_segments_by_character=False, classification_backend="fast2", vac_assoc_line_dist_max=1.30, vac_assoc_angle_max_deg=25.0, vac_assoc_followup_dist_mult=1.35, filter_contained_loops_mode=None, dist_thresh_multiplier=None, auto_crossover_n=AUTO_CROSSOVER_N, resolve_hcp_displacement=True, composite_plane="fitted"):
    """
    Process a single cascade using the specified method.
    
    Args:
        cascade: Cascade data
        method: Method to use (standard, fast, fast2, gpu, cuda)
        isPlotData: Whether to plot data
        isHullArea: Whether to compute hull area
        min_loops_to_plot: Minimum number of loops to plot
        max_plots: Maximum number of plots
        low_memory: Whether to use low memory mode
        alpha_value: Alpha parameter for alpha shape calculation
        inflation_factor: Factor for loop inflation
        debug_hull: Whether to show debug plots for hull calculation
        use_habit_plane_loops: Whether to use habit plane loop processing
        debug_habit_plane: Whether to output debug information for habit plane calculation
        plot_segment_character: Whether to create matplotlib segment character analysis plots
        color_segments_by_character: Whether to color loop segments by their dislocation character in plotDefectLoop
        classification_backend: Backend for classification neighborhood construction
            ('standard', 'fast', 'fast2', 'gpu', 'cuda')
        vac_assoc_line_dist_max: Absolute max line-to-point distance for vacancy association
        vac_assoc_angle_max_deg: Max allowed angle change during vacancy association
        vac_assoc_followup_dist_mult: Follow-up distance multiplier after first assignment
        filter_contained_loops_mode: 'full', 'partial', or 'none'. Defaults to 'partial' for HCP, 'none' otherwise.
        dist_thresh_multiplier: Multiplier for nearest neighbor distance threshold. Defaults to 1.5 for HCP, 1.0 otherwise.
        resolve_hcp_displacement: Enable HCP signed-displacement resolution; False disables it.
        composite_plane: HCP composite outline plane: "fitted" (default) or "basal".
        
    Returns:
        Processed cascade with additional data
    """
    if composite_plane not in ("fitted", "basal"):
        raise ValueError("composite_plane must be 'fitted' or 'basal'")
    # Initialize CrystalPhysics for this cascade
    set_crystal_physics(cascade)
    
    structure = get_structure(cascade)
    if filter_contained_loops_mode is None:
        filter_contained_loops_mode = 'partial' if structure == 'hcp' else 'none'
    if dist_thresh_multiplier is None:
        dist_thresh_multiplier = 1.5 if structure == 'hcp' else 1.0

    # Prepare cascade data
    order_cluster_members(cascade)
    cascade['eigen_features'] = {}
    for cid in cascade['cluster_sizes']:
        cascade['eigen_features'][cid] = {}
        cascade['eigen_features'][cid]['coords'] = [list(map(float, cascade['coords'][i][:3])) for i in cascade['clusters'][cid]]
    
    n_plots = 0
    # Set up parameters
    # Get structure-aware nn1 distance
    nn1_raw, _, _ = get_nn_distances(cascade)
    nn1 = nn1_raw + 0.05
    borderSizes = {}
    # Interior rows, counted apart: interstitial and vacancy loops belong to two populations.
    interior = {'interstitial': 0, 'vacancy': 0}
    hulls = {}
    loops = {}
    borderPoints = {}
    bulkPoints = {}
    compLinesAll = {}
    linesDataAll = {}
    comp_n_sia_map = {}
    
    # Shared lattice groups can be reused across ML/dislocation stages.
    triads, pairs = get_or_build_lattice_groups(cascade)

    # Ensure/augment n_free_sia. In dislocations_only mode, ML enrichment path
    # may be skipped; also, small interstitial clusters can be skipped by loop
    # processing. Populate point-defect orientation lines here so
    # label_coordinates can still assign orientations for those defects.
    point_defect_lines = getPointDefectLines(cascade, triads, pairs)
    if not cascade.get('n_free_sia'):
        cascade['n_free_sia'] = point_defect_lines
    else:
        seen = set()
        for entry in cascade['n_free_sia']:
            if isinstance(entry, (list, tuple)) and len(entry) >= 1:
                pts = entry[0]
                if isinstance(pts, (list, tuple)):
                    seen.add(tuple(pts))
        for entry in point_defect_lines:
            pts = entry[0] if isinstance(entry, (list, tuple)) and len(entry) >= 1 else None
            if not isinstance(pts, (list, tuple)):
                continue
            key = tuple(pts)
            if key in seen:
                continue
            cascade['n_free_sia'].append(entry)
            seen.add(key)

    index = 0
    vacancy_assoc_cfg = {
        'vac_assoc_line_dist_max': vac_assoc_line_dist_max,
        'vac_assoc_angle_max_deg': vac_assoc_angle_max_deg,
        'vac_assoc_followup_dist_mult': vac_assoc_followup_dist_mult,
    }
    if structure == 'hcp':
        for previous in (cascade.get('savi') or {}).values():
            if isinstance(previous, dict):
                for key in ('sheets', 'rim_budget'):
                    previous.pop(key, None)
    # Process each cluster
    for cid, sz in cascade['cluster_sizes'].items():
        if cid not in cascade['eigen_features'] or abs(sz) <= 6:
            borderSizes[cid] = abs(sz)
            continue
        
        logger.info(f"Processing: {cid}, {sz}")
        borderSizes[cid] = abs(sz)
        clusterLi = cascade['clusters'][cid]
        loop_type = 'vacancy' if sz < 0 else 'interstitial'
        line_source = 'vac_triad' if loop_type == 'vacancy' else 'triad'

        # PBC: unwrap cluster coordinates so boundary-spanning clusters
        # are analysed in a contiguous coordinate frame.
        _pbc_saved = None
        if _cluster_spans_pbc(cascade, cid):
            _pbc_saved = _pbc_unwrap_cluster(cascade, cid)
            # Invalidate stale line data computed from wrapped coordinates
            set_line_data(cascade, cid, None)

        # --- Common preprocessing for all methods ---
        # Reuse line-data computed during ML stage when available.
        linesData = get_line_data(cascade, cid)
        if linesData is None:
            linesData = lineFeatsForCluster(cascade, cid, triads, pairs, vacancy_assoc_cfg=vacancy_assoc_cfg)
            set_line_data(cascade, cid, linesData)
        lines = linesData['lines']
        linesDataAll[cid] = linesData

        totalLines = getTotalLines(linesData['allLines'])
        totalMainLines = getTotalLines(linesData['lines'])
        allLines = list(filter(lambda x: 'del' not in x and 'parent' not in x, linesData['allLines']))
        mainLines = list(filter(lambda x: 'del' not in x and 'parent' not in x, linesData['lines']))
        
        if loop_type == 'vacancy' and len(mainLines) == 0:
            continue
        if loop_type != 'vacancy' and (len(allLines) < 4 or totalLines < 4):
            continue
        
        # --- Method-specific part: distance calculations ---
        if method == "standard":
            # Standard approach - calculate attributes and find components
            if loop_type == 'vacancy':
                base_lines = linesData['lines']
                analysis_points = linesData['pointsV']
                total_for_attrs = totalMainLines
            else:
                base_lines = linesData['lines'] if linesData['lines'] else linesData['allLines']
                analysis_points = linesData['pointsI'] if linesData['lines'] else linesData['pointsV']
                total_for_attrs = totalLines
            analysis_lines = list(filter(lambda x: 'del' not in x and 'parent' not in x, base_lines))
            attrs = cookLineAttrs(cascade, cid, analysis_lines, analysis_points, total_for_attrs, low_memory,
                                  backend=classification_backend)
            components = findComponents(attrs, cascade)
            
            # Add dislocation direction info
            for comp in components[1][0]:
                comp.append(findDislocationDirection(comp, analysis_lines))
            
            # Get the component class
            curClass = findComponentClass(attrs, *components)
            curClassName = str(curClass[0])+'-'+curClass[1]
            # Handle both integer (cubic) and string (HCP) orientation names
            if curClass[0] == 1:
                curClassName += '-'+'|'.join([x if isinstance(x, str) else orientName.get(x, str(x)) for x in _member_order(curClass[2])])
            
            # Add the component info to the cascade
            lineFeat = getLineFeat(linesData, clusterLi)
            store_cluster_labels(lineFeat, components[1], components[2], curClassName, cascade, cid)
            
            # Process each component for loops and reduction
            reduction = 0
            loop_counter = 0  # NEW: Track loop index per cluster
            if len(components[1][0]) >= 1:
                sorted_comps = sorted(components[1][0], key=lambda c: _component_size_for_loop(list(map(lambda i: analysis_lines[i], c[2])), loop_type), reverse=True)
                for comp in sorted_comps:
                    if loop_type == 'interstitial' and not comp[0]:
                        continue

                    # Calculate surface/boundary points
                    structure = get_structure(cascade)
                    verdict = comp[3].get('verdict')
                    surfaceNeighLimit = get_surface_neigh_limit(structure, verdict)
                    compLines_full = list(map(lambda i: analysis_lines[i], comp[2]))

                    # Split a component into spatially-connected sub-groups so that
                    # distant bunches merged by the collinear line grouping are not
                    # analysed as one loop. A contiguous component yields one group
                    # (== all lines) and behaves exactly as before.
                    for _sub_idx in _split_lines_by_contiguity(compLines_full, cascade, cid, nn1):
                        compLines = [compLines_full[i] for i in _sub_idx]
                        if len(compLines) < 3:
                            continue
                        dists = lil_matrix((len(compLines), len(compLines)), dtype=np.bool_)

                        for i in range(len(compLines)):
                            for j in range(i+1, len(compLines)):
                                dist = compLines[i]['forceAlign']['eq'].distance_to(compLines[j]['forceAlign']['eq'])
                                dists[i,j] = (dist < nn1) & (compLines[i]['forceAlign']['type1'] == compLines[j]['forceAlign']['type1'])

                        mask = dists.T + dists
                        nNeighs = mask.sum(axis=1)
                        borderLnMask, border_selection = _component_border_mask(
                            compLines, nNeighs, surfaceNeighLimit, structure, alpha_value)

                        # Process border and bulk points
                        compBorderLines = list(compress(compLines, borderLnMask))

                        if filter_contained_loops_mode == 'partial':
                            compLines, compBorderLines = prune_lines_by_larger_loops(compLines, compBorderLines, cid, loops, loop_type)
                            if len(compBorderLines) < 3:
                                continue

                        if cid not in borderPoints:
                            borderPoints[cid] = []

                        for ln in compBorderLines:
                            if 'mainPoints' not in ln:
                                continue
                            borderPoints[cid] += [clusterLi[x[1]] for x in ln['mainPoints']]

                        # Calculate reduction
                        totalSize = _component_size_for_loop(compLines, loop_type)
                        borderSize = _component_size_for_loop(compBorderLines, loop_type)
                        reduction += max(0, totalSize - borderSize)
                        comp_label = comp[1]
                        comp_n_sia_map.setdefault(cid, {})[comp_label] = totalSize

                        # Process hull areas and loops if requested. After the
                        # split a sub-group may be small, so gate interstitial
                        # significance on size too (comp[0] alone reflects the
                        # pre-split, possibly merged, component).
                        if loop_type == 'vacancy':
                            is_significant = totalSize >= MIN_SIZE_FOR_LOOP
                        else:
                            is_significant = bool(comp[0]) and totalSize >= MIN_SIZE_FOR_LOOP

                        n_loops_before = len(loops.get(cid, []))
                        process_hull_and_loops(
                            cid, comp, compBorderLines, nn1, isHullArea,
                            cascade, hulls, loops, comp[3]['verdict'], comp[3]['orient'],
                            alpha_value=alpha_value, inflation_factor=inflation_factor,
                            is_significant=is_significant,
                            loop_index=loop_counter,  # NEW: Pass loop index
                            loop_type=loop_type,
                            line_source=line_source,
                            component_size=totalSize,
                            comp_label=comp_label,
                            n_sia=totalSize,
                            debug_plot=debug_hull,
                            use_habit_plane_loops=use_habit_plane_loops, debug_habit_plane=debug_habit_plane,
                            border_selection=border_selection, contour_source_lines=compLines
                        )
                        if structure == 'hcp' and len(loops.get(cid, [])) > n_loops_before:
                            _fit_full_hcp_rim(cascade, loops[cid][-1], compLines)
                        if comp[3].get('parent_resultant') and len(loops.get(cid, [])) > n_loops_before:
                            loops[cid][-1]['parent_resultant'] = comp[3]['parent_resultant']

                        loop_counter += 1  # NEW: Increment for next loop in this cluster

        elif method in ["fast", "fast2", "gpu", "cuda", "kdtree", "auto"]:
            # Fast/Fast2/GPU approaches - use optimized distance calculations.
            # Match the standard path for interstitials: when refined main lines
            # exist, build components from them instead of from all lines.
            if loop_type == 'vacancy':
                distLines = mainLines
            else:
                distLines = mainLines if len(mainLines) else allLines
            if len(distLines) == 0:
                continue
            # Variants without a Burgers vector of their own (FCC <411>) count
            # only where their parent is evidenced; the others take back the
            # reading they had without the variant templates, before any
            # adjacency is built.
            _revert_unpromoted_variants(distLines, cascade, nn1 * dist_thresh_multiplier)
            # Use family_code for HCP-aware grouping (numba-friendly integer)
            allLinesA = np.array([x['forceAlign'].get('family_code', 0) for x in distLines], dtype=np.int64)
            allLinesR = np.array([x['forceAlign']['eq'].r for x in distLines])
            allLinesT = np.array([x['forceAlign']['eq'].t for x in distLines])

            dist_thresh = nn1 * dist_thresh_multiplier

            # method="auto": pick the fastest backend for THIS cluster's size.
            # Small clusters -> dense numba (fast2); large -> sub-quadratic kdtree.
            # The crossover (auto_crossover_n) is machine-tunable.
            eff_method = method
            if method == "auto":
                eff_method = "kdtree" if len(distLines) >= auto_crossover_n else "fast2"

            if eff_method == "fast":
                # Fast method - use Numba vectorized implementation
                dists = getDists1_numba_vectorized(allLinesA, allLinesR, allLinesT, cascade['box'][0], dist_thresh)
            elif eff_method == "fast2":
                # Fast2 method - use more optimized Numba vectorized implementation
                dists = getDists2_numba_vectorized(allLinesA, allLinesR, allLinesT, cascade['box'][0], dist_thresh)
            elif eff_method == "kdtree":
                # KD-tree method - sub-quadratic sparse adjacency (benchmark target
                # against fast2). Feed it the lines' actual lattice sites so the
                # spatial pre-filter is line-length agnostic.
                _site_coords = []
                _site_line_idx = []
                _ncoord = len(cascade['coords'])
                for _li, _ln in enumerate(distLines):
                    _mp = _ln.get('mainPoints') or _ln.get('points') or []
                    for _p in _mp:
                        _loc = _p[1] if isinstance(_p, (list, tuple)) else _p
                        _gi = clusterLi[_loc] if _loc < len(clusterLi) else None
                        if _gi is None or _gi >= _ncoord:
                            continue
                        _site_coords.append(cascade['coords'][_gi][:3])
                        _site_line_idx.append(_li)
                try:
                    dists = getDists_kdtree(
                        allLinesA, allLinesR, allLinesT, cascade.get('box', [0, 0, 0]),
                        dist_thresh,
                        np.asarray(_site_coords, dtype=float) if _site_coords else np.zeros((0, 3)),
                        np.asarray(_site_line_idx, dtype=np.intp))
                except Exception as _kd_err:
                    # Defensive: never let auto/kdtree fail a cluster — fall back.
                    logger.warning("kdtree backend failed for cid=%s (%s); using fast2", cid, _kd_err)
                    dists = getDists2_numba_vectorized(allLinesA, allLinesR, allLinesT, cascade['box'][0], dist_thresh)
            elif eff_method == "gpu":
                # GPU method - use CuPy implementation
                dists = getDists_cupy_vectorized(allLinesA, allLinesR, allLinesT, cascade['box'][0], dist_thresh)
            else:  # eff_method == "cuda"
                # CUDA method - use CUDA kernel implementation
                dists = getDists_cuda(allLinesA, allLinesR, allLinesT, cascade['box'][0], dist_thresh)
            
            # Common processing for fast/fast2/gpu methods
            # Convert to proper format based on the type of dists
            if isinstance(dists, np.ndarray):
                mask = dists + dists.T
            else:
                # Sparse backends (kdtree, cuda): keep CSR so per-component
                # row/column slicing below stays cheap.
                mask = (dists.T + dists).tocsr()

            # Variant -> parent table (HCP, FCC; None for BCC): primitives with
            # different readings that share a parent translation are parallel
            # about that shared parent. Identical readings keep the strict test.
            # Cap groups and the pair-field estimate need zigzag rows (HCP).
            parent_tbl = get_parent_table(cascade)
            # HCP interstitial cluster of two or more flat sheets: lines of different sheets are not joined.
            _sheets = None
            if loop_type == 'interstitial' and get_structure(cascade) == 'hcp':
                _sheets = _cluster_sheets(cascade, cid, distLines)
                if _sheets is not None:
                    cascade.setdefault('savi', {}).setdefault(cid, {})['sheets'] = dict(
                        n_sheets=len(_sheets['sheets']), survivors=int(_sheets['n_atoms']),
                        survivors_in_sheets=int(_sheets['n_assigned']),
                        sheet_sizes=[int(len(sh['indices'])) for sh in _sheets['sheets']],
                        normals=[[round(float(x), 5) for x in sh['normal']] for sh in _sheets['sheets']])
            def emit_components(mask, _sheets, loops, hulls, compLinesAll, bulkPoints, borderPoints, comp_n_sia_map):
                if _sheets is not None:
                    mask = _cut_between_groups(mask, _sheets['group'])
                _line_group = _sheets['group'] if _sheets is not None else None
                _family = ([], {})
                if parent_tbl is not None and parent_tbl.zigzag_rows:
                    from .parent_directions import line_reading as _line_reading
                    _names = [_line_reading(ln.get('forceAlign', {}), parent_tbl) for ln in distLines]
                    _pool = _cluster_pair_pool(linesData, cascade, cid)
                    _family = _family_group_decisions(distLines, _names, parent_tbl, cascade, cid, nn1, loop_type,
                                                      pool=_pool, line_group=_line_group)
                if parent_tbl is not None:
                    mask, _parent_comps = _resolve_parent_components(
                        mask, distLines, parent_tbl, cascade, dist_thresh, eff_method, allLinesR,
                        MIN_SIZE_FOR_LOOP, family=_family, line_group=_line_group)
                # Members of components that mix readings or carry half-steps; a
                # component of one straight direction is the unchanged strict one.
                _parent_member = set(
                    i for pc in (_parent_comps if parent_tbl is not None else [])
                    if len(pc['resultant']['variant_counts']) > 1
                    or any(parent_tbl.is_variant(k) for k in pc['resultant']['variant_counts'])
                    for i in pc['members'])

                n_components, labels = connected_components(csgraph=mask, directed=False, return_labels=True)
                comps = np.unique(labels, return_counts=True)
                nNeighs = mask.sum(axis=1)
                reduction = 0
            
                comps_list = sorted(list(zip(comps[0], comps[1])), key=lambda x: x[1], reverse=True)
                loop_counter = 0  # sequential loop index across (component, sub-group)
                _emitted_lines = {}
                # Family groups decided as a cap pair or a lens: one loop each on the
                # mid-plane, emitted first (largest first) so later pieces are pruned
                # against them as usual.
                _fam_dec, _fam_member = _family
                for _d in sorted([d for d in _fam_dec if d['route'] in ('pair', 'lens')], key=lambda d: -d['n']):
                    if not isHullArea:
                        break
                    _lines = [distLines[i] for i in _d['members']]
                    _before = len(loops.get(cid, []))
                    _size = _keep_large_hcp(_d['n'], _lines, cascade, cid, loop_type)
                    from .lines_misc import get_current_crystal_physics as _gccp
                    _emit_projected_loop(cid, cascade, hulls, loops, _lines, _d['test'], _d['b'],
                                         parent_tbl.unit(_d.get('projection_b') or _d['b']), parent_tbl,
                                         _gccp(cascade), nn1, isHullArea,
                                         alpha_value, inflation_factor, debug_hull, line_source, loop_type,
                                         _size, f"family_{_d['route']}:{loop_counter}")
                    if len(loops.get(cid, [])) > _before:
                        _lp = loops[cid][-1]
                        _lp['parent_resultant'] = dict(_d['resultant'] or {}, label=_d['b'],
                                                       indices=tuple(parent_tbl.indices[_d['b']]),
                                                       rule='cap_geometry_' + _d['route'])
                        _lp['family_group'] = dict(route=_d['route'], b=_d['b'], group_sizes=_d['group_sizes'],
                                                   resultant=_d['resultant'], test=_d['test'],
                                                   pair_field=_d.get('pair_field'),
                                                   burgers_source=_d.get('burgers_source'),
                                                   confidence=_d.get('confidence'), note=_d.get('note'),
                                                   geometry_b=_d.get('geometry_b'))
                        _record_reading(_lp, _d.get('reading'), _lines, parent_tbl, cascade, cid)
                        if _sheets is not None:
                            _lp['sheet'] = _sheet_record(_sheets, _d['members'])
                        comp_n_sia_map.setdefault(cid, {})[_lp['comp_label']] = _size
                        loop_counter += 1
                for compIndex, (comp, compSz) in enumerate(comps_list):
                    if compSz < MIN_SIZE_FOR_LOOP:
                        continue

                    compMask = labels == comp
                    compLines_full = list(compress(distLines, compMask))
                    comp_global_idx = np.where(compMask)[0]  # rows of ``mask``/``distLines``

                    # Split spatially-disjoint bunches (collinear lines joined by the
                    # perpendicular grouping) into separate loops up front. A contiguous
                    # component yields one sub-group (all lines) → identical behavior.
                    # Components resolved by the parent table are split on their
                    # lattice sites (see _split_lines_by_contiguity).
                    _parent_resolved = parent_tbl is not None and bool(
                        _parent_member.intersection(comp_global_idx.tolist()))
                    _sub_groups = _split_lines_by_contiguity(compLines_full, cascade, cid, nn1,
                                                             sites_only=_parent_resolved)
                    for _sub_i, _sub_idx in enumerate(_sub_groups):
                        _sub_idx = np.asarray(_sub_idx, dtype=int)
                        compLines = [compLines_full[i] for i in _sub_idx]
                        sub_global = comp_global_idx[_sub_idx]
                        sub_compSz = len(sub_global)
                        if sub_compSz < MIN_SIZE_FOR_LOOP:
                            continue
                        totalSize = _component_size_for_loop(compLines, loop_type)
                        # In a cluster resolved sheet by sheet the size of a component is the number of surviving
                        # interstitials on its lines: the line count minus attached sites is not additive over the
                        # sheets and can be zero for a whole sheet.
                        _line_count_size = totalSize
                        if _sheets is not None:
                            totalSize = max(totalSize, len(_line_survivors(compLines, cascade, cid)[1]))
                        else:
                            totalSize = _keep_large_hcp(totalSize, compLines, cascade, cid, loop_type)

                        if totalSize < MIN_SIZE_FOR_LOOP:
                            continue

                        # Check orientation consistency
                        orients = np.unique([x['forceAlign']['typeSigned'] for x in compLines], axis=0, return_counts=True)
                        # Order by count only (ties between numpy rows cannot be compared).
                        orients = sorted(zip(orients[1], orients[0]), key=lambda x: x[0])

                        # Resultant rule for components joined through shared
                        # parents (HCP); None for cubic and for one straight direction.
                        parent_rec = (parent_resultant_for_lines(compLines, get_structure(cascade))
                                      if parent_tbl is not None else None)

                        # Burgers direction of a table component: the family-group
                        # decision when it covers the component, else the pair field
                        # (dumbbell axes as fallback, see composite_caps.burgers_choice).
                        burgers_est = None
                        if parent_rec is not None and parent_tbl.zigzag_rows:
                            _di = {_fam_member.get(int(i)) for i in sub_global}
                            if len(_di) == 1 and None not in _di:
                                _d = _fam_dec[next(iter(_di))]
                                burgers_est = dict(label=_d['b'], burgers_source=_d.get('burgers_source'),
                                                   confidence=_d.get('confidence'), note=_d.get('note'),
                                                   resultant=_d.get('resultant'), pair_field=_d.get('pair_field'),
                                                   reading=_d.get('reading'))
                            else:
                                burgers_est = _component_burgers(compLines, parent_tbl, cascade, cid, _pool,
                                                                 LOOP_CONTIGUITY_NN_MULT * nn1)
                            _lab = burgers_est.get('label')
                            if _lab is not None and _lab != parent_rec.get('label'):
                                parent_rec = dict(parent_rec, label=_lab, indices=tuple(parent_tbl.indices[_lab]),
                                                  burgers_family=parent_tbl.family[_lab],
                                                  burgers_type=parent_tbl.burgers_type[_lab],
                                                  rule='pair_field' if burgers_est.get('burgers_source') == 'pair_field'
                                                  else parent_rec.get('rule'))

                        if parent_rec is None and len(orients) > 1 and orients[0][0] / orients[1][0] < 2:
                            continue

                        orient = sum(map(abs, orients[0][1]))
                        orient_full = orients[0][1]
                        _vacancy_parent = None
                        if parent_rec is not None:
                            orient_full = np.array(parent_rec['indices'])
                            orient = sum(map(abs, orient_full))
                        elif loop_type == 'vacancy' and parent_tbl is not None and parent_tbl.zigzag_rows:
                            _vacancy_parent = _vacancy_pair_parent(compLines, parent_tbl, cascade, cid, _pool,
                                                                   LOOP_CONTIGUITY_NN_MULT * nn1)
                            if _vacancy_parent is not None:
                                orient_full = np.array(parent_tbl.indices[_vacancy_parent['label']])
                                orient = sum(map(abs, orient_full))

                        # Get structure-aware surface neighbor limit
                        structure = get_structure(cascade)

                        # Try to extract verdict from component lines
                        # For HCP: verdict is burgers_family string ('<a>', '<c>', '<c+a>')
                        # For BCC/FCC: verdict is orient (sum of abs orientation indices)
                        verdict = None
                        if parent_rec is not None and structure == 'hcp':
                            verdict = parent_rec['burgers_family']
                        elif structure == 'hcp' and compLines:
                            # Extract burgers_family from first line (all lines in component should have same family)
                            verdict = compLines[0].get('forceAlign', {}).get('burgers_family')
                        else:
                            # For BCC/FCC, use orient as verdict
                            verdict = orient

                        surfaceNeighLimit = get_surface_neigh_limit(structure, verdict)
                        # Border classification should be component-local. Using the
                        # global neighbor count can hide true border lines when nearby
                        # lines from other connected pieces inflate the count.
                        compGraph = mask[sub_global][:, sub_global]
                        compNeighs = np.asarray(compGraph.sum(axis=1)).ravel()
                        borderLnMask, border_selection = _component_border_mask(
                            compLines, compNeighs, surfaceNeighLimit, structure, alpha_value)

                        # Process border and bulk points early for partial filtering
                        compBorderLines = list(compress(compLines, borderLnMask))
                        bulkLines = list(compress(compLines, ~borderLnMask))

                        if filter_contained_loops_mode == 'partial':
                            compLines, compBorderLines = prune_lines_by_larger_loops(compLines, compBorderLines, cid, loops, loop_type)
                            if len(compBorderLines) < 3:
                                continue
                            totalSize = _line_count_size = _component_size_for_loop(compLines, loop_type)
                            if _sheets is not None:
                                totalSize = max(totalSize, len(_line_survivors(compLines, cascade, cid)[1]))
                            else:
                                totalSize = _keep_large_hcp(totalSize, compLines, cascade, cid, loop_type)
                            if totalSize < MIN_SIZE_FOR_LOOP:
                                continue

                        # Store component lines
                        if cid not in compLinesAll:
                            compLinesAll[cid] = []

                        compLinesAll[cid].append(([], [], []))

                        for ln in compLines:
                            mnPoints = ln.get('mainPoints', ln.get('points', None))
                            if not mnPoints:
                                continue

                            compLinesAll[cid][-1][0].append([clusterLi[x[1]] for x in mnPoints])
                            compLinesAll[cid][-1][1].append(ln['id'])
                            orient_info = ln['forceAlign']['type1'] if 'forceAlign' in ln and 'type1' in ln['forceAlign'] else None
                            compLinesAll[cid][-1][2].append(orient_info)

                        if cid not in bulkPoints:
                            bulkPoints[cid] = []

                        bulkPoints[cid].append([])

                        for ln in bulkLines:
                            mnPoints = ln.get('mainPoints', ln.get('points', None))
                            if not mnPoints:
                                continue

                            bulkPoints[cid][-1] += [clusterLi[x[1]] for x in mnPoints]

                        if cid not in borderPoints:
                            borderPoints[cid] = []

                        for ln in compBorderLines:
                            mnPoints = ln.get('mainPoints', ln.get('points', None))
                            if not mnPoints:
                                continue

                            borderPoints[cid] += [clusterLi[x[1]] for x in mnPoints]

                        # Calculate reduction
                        borderSize = _component_size_for_loop(compBorderLines, loop_type)
                        reduction += max(0, _line_count_size - borderSize)
                        # Unique label per (component, sub-group); base label kept when
                        # the component is contiguous (single sub-group).
                        comp_label = int(comp) if len(_sub_groups) == 1 else int(comp) * 1000 + _sub_i
                        comp_n_sia_map.setdefault(cid, {})[comp_label] = totalSize

                        # Vacancy significance is size-only.
                        if loop_type == 'vacancy':
                            is_significant = totalSize >= MIN_SIZE_FOR_LOOP
                        else:
                            # Keep legacy interstitial behavior.
                            nMain = len(lines)
                            multiplier = 15
                            maxLimit = 3
                            minLinesInGroup = 1
                            if nMain > multiplier:
                                minLinesInGroup = math.ceil(nMain / multiplier)
                                if minLinesInGroup > maxLimit:
                                    minLinesInGroup = maxLimit
                            comp_main_line_count = 0
                            for idx in sub_global:
                                if idx < len(lines):
                                    comp_main_line_count += 1
                            is_significant = (comp_main_line_count > minLinesInGroup and
                                              sub_compSz >= MIN_SIZE_FOR_LOOP and
                                              totalSize >= MIN_SIZE_FOR_LOOP)

                        n_loops_before = len(loops.get(cid, []))
                        _mid_pts = None
                        # Mid-height plane between two member sheets: HCP caps only
                        # (zigzag rows); FCC Frank sheets keep the habit-plane centre.
                        if parent_rec is not None and parent_tbl.zigzag_rows:
                            _mid_pts = [xyz for ln in compLines for xyz in _line_sites(ln, cascade, cid)]
                        process_hull_and_loops(cid, compLines, compBorderLines, nn1, isHullArea,
                                              cascade, hulls, loops, orient, orient_full,
                                              alpha_value=alpha_value, inflation_factor=inflation_factor,
                                              is_significant=is_significant,
                                              loop_index=loop_counter,
                                              loop_type=loop_type,
                                              line_source=line_source,
                                              component_size=totalSize,
                                              comp_label=comp_label,
                                              n_sia=totalSize,
                                              debug_plot=debug_hull,
                                              use_habit_plane_loops=use_habit_plane_loops, debug_habit_plane=debug_habit_plane,
                                              border_selection=border_selection, contour_source_lines=compLines,
                                              mid_height_points=_mid_pts)
                        if len(loops.get(cid, [])) > n_loops_before:
                            _emitted_lines[id(loops[cid][-1])] = compLines
                            if _vacancy_parent is not None:
                                loops[cid][-1]['pair_field_parent'] = _vacancy_parent
                            if _sheets is not None:
                                loops[cid][-1]['sheet'] = dict(_sheet_record(_sheets, sub_global),
                                                               size_rule='surviving interstitials on the lines',
                                                               line_count_size=int(_line_count_size))
                            _di = {_fam_member.get(int(i)) for i in sub_global}
                            if len(_di) == 1 and None not in _di:
                                _d = _fam_dec[_di.pop()]
                                loops[cid][-1]['family_group'] = dict(route=_d['route'], b=_d['b'],
                                                                      group_sizes=_d['group_sizes'],
                                                                      resultant=_d['resultant'],
                                                                      pair_field=_d.get('pair_field'),
                                                                      burgers_source=_d.get('burgers_source'),
                                                                      confidence=_d.get('confidence'),
                                                                      note=_d.get('note'),
                                                                      coherence=_d.get('coherence'))
                        if parent_rec is not None and len(loops.get(cid, [])) > n_loops_before:
                            # Members, resultant, purity and angle of the resultant rule
                            # that labelled this loop; the same rule on the lines that
                            # survived containment pruning is kept alongside.
                            rec = dict(parent_rec)
                            if burgers_est is not None:
                                rec['burgers_estimate'] = burgers_est
                            after = parent_resultant_for_lines(compLines, structure)
                            if after is not None and after.get('variant_counts') != parent_rec.get('variant_counts'):
                                rec['after_pruning'] = after
                            loops[cid][-1]['parent_resultant'] = rec
                            if burgers_est is not None:
                                _record_reading(loops[cid][-1], burgers_est.get('reading'), compLines, parent_tbl,
                                                cascade, cid)
                        loop_counter += 1

                # Two caps of one c / c+a loop -> one loop on their mid-plane.
                if parent_tbl is not None and parent_tbl.zigzag_rows and loops.get(cid):
                    _composite_caps_for_cluster(
                        cid, cascade, loops, hulls, _emitted_lines, parent_tbl, nn1, isHullArea,
                        alpha_value=alpha_value, inflation_factor=inflation_factor,
                        debug_hull=debug_hull, line_source=line_source)
                    # Relaxed objects read 'transformed' -> one composite each (basal footprint,
                    # outer-rim segments, small loops inside as child segments).
                    _composites_for_cluster(cid, cascade, loops, parent_tbl, alpha_value=alpha_value,
                                            inflation_factor=inflation_factor, composite_plane=composite_plane,
                                            sheet_info=_sheets)

                if parent_tbl is not None and parent_tbl.zigzag_rows and _sheets is None:
                    for lp in loops.get(cid, []):
                        _fit_full_hcp_rim(cascade, lp, _emitted_lines.get(id(lp), ()))
                return reduction

            outputs = (loops, hulls, compLinesAll, bulkPoints, borderPoints, comp_n_sia_map)
            reduction = emit_components(mask, _sheets, *outputs)
            if _sheets is not None:
                from .hcp_rim import competing_sheets, choose_rim, pair_field_population, parent_rule, pieces_net
                if parent_rule(cascade) != 'v25':
                    # HD-003: what the pieces read together, kept for the annotation of their loops
                    cascade['savi'][cid]['pieces_net'] = pieces_net(cascade, cid, linesData, loops.get(cid, []))
                population = (competing_sheets(cascade, cid, linesData, loops.get(cid, []), parent_tbl)
                              or pair_field_population(cascade, cid, linesData, loops.get(cid, []), parent_tbl))
                if population is not None:
                    # Preserve previously adopted atoms in other clusters. Only publish bookkeeping
                    # from the selected interpretation (including border and bulk membership).
                    trial = ({k: v for k, v in loops.items() if k != cid}, {}, {}, {}, {}, {})
                    trial_reduction = emit_components(mask, None, *trial)
                    budget = choose_rim(cascade, cid, linesData, trial[0].get(cid, []), population,
                                        sheet_loops=loops.get(cid, []))
                    cascade['savi'][cid]['rim_budget'] = budget
                    if budget['decision'] == 'parent':
                        for output, candidate in zip(outputs, trial):
                            if cid in candidate:
                                output[cid] = candidate[cid]
                            else:
                                output.pop(cid, None)
                        reduction = trial_reduction
                    elif budget.get('reason') == 'no_single_full_parent':
                        budget['dissociated'] = _dissociated_parent(
                            cid, cascade, hulls, loops, linesData, budget, parent_tbl, nn1, isHullArea, alpha_value,
                            inflation_factor, debug_hull, line_source, loop_type)
                    for lp in loops.get(cid, []):
                        lp['rim_budget'] = budget

            # Classify this cluster (using the already-computed linesData)
            classify_line_count = totalMainLines if loop_type == 'vacancy' else totalLines
            if classify_line_count >= 4:
                try:
                    lineFeat = getLineFeat(linesData, clusterLi)
                    if loop_type == 'vacancy':
                        base_class_lines = linesData['lines']
                        class_points = linesData['pointsV']
                        class_total_lines = totalMainLines
                    else:
                        base_class_lines = linesData['lines'] if linesData['lines'] else linesData['allLines']
                        class_points = linesData['pointsI'] if linesData['lines'] else linesData['pointsV']
                        class_total_lines = totalLines
                    class_lines = list(filter(lambda x: 'del' not in x and 'parent' not in x, base_class_lines))
                    attrs = cookLineAttrs(cascade, cid, class_lines, class_points,
                                          class_total_lines, low_memory, backend=classification_backend)
                    components = findComponents(attrs, cascade)
                    for comp in components[1][0]:
                        comp.append(findDislocationDirection(comp, class_lines))
                    curClass = findComponentClass(attrs, *components)
                    curClassName = str(curClass[0]) + '-' + curClass[1]
                    if curClass[0] == 1:
                        curClassName += '-' + '|'.join(
                            [x if isinstance(x, str) else orientName.get(x, str(x)) for x in _member_order(curClass[2])])
                    store_cluster_labels(lineFeat, components[1], components[2], curClassName, cascade, cid)
                except Exception as e:
                    logging.warning(f"Classification failed for cluster {cid}: {e}")

        # Common post-processing for all methods
        if cid in comp_n_sia_map:
            if 'savi' not in cascade:
                cascade['savi'] = {}
            if cid not in cascade['savi']:
                cascade['savi'][cid] = {}
            cascade['savi'][cid]['comp_n_sia'] = comp_n_sia_map[cid]
        borderSizes[cid] -= reduction
        interior[loop_type] += reduction
        
        # Filter out smaller loops contained within larger loops
        if cid in loops and filter_contained_loops_mode == 'full':
            loops[cid] = filter_contained_loops(loops[cid])

        # Tag loops from boundary-spanning clusters
        if _pbc_saved is not None and cid in loops:
            box = cascade.get('box', [0, 0, 0])
            # Compute unwrapped extent (coords are still unwrapped at this point)
            cl = cascade['clusters'][cid]
            ccoords = np.array([cascade['coords'][gi][:3] for gi in cl])
            extent = ccoords.max(axis=0) - ccoords.min(axis=0)
            through_dims = [dim for dim in range(3) if box[dim] > 0 and extent[dim] > box[dim] * 0.7]
            for loop_data in loops[cid]:
                loop_data['spans_pbc'] = True
                if through_dims:
                    loop_data['pbc_network'] = True

        # Visualization if requested
        if isPlotData and len(loops.get(cid, [])) >= min_loops_to_plot and n_plots < max_plots:
            plotDefectLoop([], np.array(cascade['coords'])[:,:3], 
                    compLinesAll.get(cid, []), bulkPoints.get(cid, []), 
                    borderPoints.get(cid, []), loops.get(cid, []), 
                    color_segments_by_character=color_segments_by_character)
            
            # Additional segment character analysis plot if requested
            if plot_segment_character:
                for loop_data in loops.get(cid, []):
                    if 'character_analysis' in loop_data:
                        # Get component info for this cluster
                        comp_obj = None
                        orient = loop_data.get('orient', 1)
                        orient_full = loop_data.get('orient_full', None)
                        habit_plane_data = loop_data.get('habit_plane_data', None)
                        loop_points_3d = loop_data.get('points', [])
                        
                        # Call the matplotlib segment character plot
                        plot_segment_character_analysis(
                            loop_data['character_analysis'], 
                            cid, 
                            comp_obj, 
                            orient, 
                            orient_full, 
                            habit_plane_data, 
                            loop_points_3d, 
                            debug=debug_habit_plane
                        )
            n_plots += 1

        # PBC: restore original (wrapped) coordinates so that
        # visualisation stays within [0, box_size].
        # The samuhLinesT fix in samuh.py ensures threshold-line
        # orientation labels are assigned correctly regardless.
        if _pbc_saved is not None:
            _pbc_restore_cluster(cascade, cid, _pbc_saved)
            # A contour stays in one image, outside the cell where the loop crosses a face.
            box = cascade.get('box', [0, 0, 0])
            bp_list = borderPoints.get(cid, [])
            if len(bp_list) > 0:
                arr = np.asarray(bp_list, dtype=float)
                if arr.ndim == 2 and arr.shape[1] >= 3:
                    for dim in range(3):
                        if box[dim] > 0:
                            arr[:, dim] = arr[:, dim] % box[dim]
                    borderPoints[cid] = arr

        index += 1
        if limit is not None and index >= limit: break
    
    # Update the cascade with results (flat, no 'expr' wrapper)
    if str(cascade.get('structure', '')).lower() == 'hcp':
        _vacancy_composites(cascade, loops, composite_plane=composite_plane)
    cascade['hulls'] = hulls
    cascade['loops'] = loops
    cascade['lines'] = linesDataAll
    cascade['components'] = compLinesAll
    cascade['border_points'] = borderPoints
    cascade['bulk_points'] = bulkPoints if method in ["fast", "fast2", "gpu", "cuda", "kdtree", "auto"] else {}
    # Frenkel pairs are the smaller of the two populations; so are the pairs left outside loop interiors.
    totalReduction = sum(interior.values())
    n_sia, n_vac = (int(cascade.get(k, cascade['n_defects'])) for k in ('n_sia', 'n_vac'))
    totalBorderDefects = min(n_sia - interior['interstitial'], n_vac - interior['vacancy'])
    cascade['n_reduction'] = totalReduction
    cascade['n_boundary'] = totalBorderDefects
    cascade['border_sizes'] = borderSizes
    if str(cascade.get('structure', '')).lower() == 'hcp' and loops:
        # One basal layer or two: an interstitial half-step contour whose readings span two bond levels, not
        # three, is one-layer c/2+p; each half-step patch becomes its own contour (hcp_layer_patches).
        from .hcp_layer_patches import VERSION as _LP_VERSION, apply_layer_patches
        _tbl = get_parent_table(cascade)
        if _tbl is not None and _tbl.zigzag_rows:
            import copy as _copy
            _before = _copy.deepcopy(cascade['loops'])
            try:
                apply_layer_patches(cascade, layer_patch_builder(cascade, nn1, alpha_value, inflation_factor), _tbl)
            except Exception:
                # the pass must never cost the run: restore the contours and say why (replay_record can redo it)
                import traceback as _tb
                for _k in list(cascade['loops'].keys()):
                    if _k in _before:
                        cascade['loops'][_k][:] = _before[_k]
                    else:
                        cascade['loops'].pop(_k)
                for _g in cascade['loops'].values():
                    for _lp in _g:
                        _lp.pop('layer_patches', None)
                cascade['hcp_layer_patches'] = dict(version=_LP_VERSION, error=_tb.format_exc()[-3000:])
                logger.warning('hcp_layer_patches failed; contours left unchanged')
    if str(cascade.get('structure', '')).lower() == 'hcp':
        # A loop needs collective displacement: a contour whose saved line axes share no direction is kept as
        # the outline of a disordered cluster and is not counted as a loop (hcp_collective).
        from .hcp_collective import apply_collective, apply_small_unread
        apply_collective(cascade)
        apply_small_unread(cascade)
    cascade['loop_stats'] = analyze_loop_lengths(cascade)
    if resolve_hcp_displacement and str(cascade.get('structure', '')).lower() == 'hcp':
        from .hcp_signed_support import resolve_hcp_displacement as _resolve_hcp_displacement
        _resolve_hcp_displacement(cascade)
    else:
        # Avoid stale results when a cascade is reanalysed with the feature off.
        cascade.pop('hcp_displacement_resolution', None)

    logger.info(f"{cascade['input_source']}, reduction: {totalReduction}, defects: {cascade['n_defects']}, boundary: {totalBorderDefects}")
    
    return cascade
