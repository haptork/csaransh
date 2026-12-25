#!/usr/bin/env python
# coding: utf-8

# In[1]:


import sys
import math
import seaborn as sns
import matplotlib.pyplot as plt
from .geo import Point, Line, use_degrees, Plane, abs2
from .utils import canonicalize_miller_type1, canonicalize_miller
from .lines_misc import forceAlign  # Use HCP-aware forceAlign from lines_misc
from .crystal_constants import get_nn_distances
import json
use_degrees()
angular_unit = 180.0/math.pi
debug = False
import numpy as np
from sklearn.neighbors import NearestNeighbors
from collections import Counter


def _pbc_unwrap_point(ref, point, box):
    """Unwrap *point* so it is the nearest PBC image to *ref*.

    Parameters
    ----------
    ref : array-like, shape (3,)
        Reference position (kept unchanged).
    point : array-like, shape (3,)
        Position to unwrap.
    box : array-like, shape (3,)
        Box dimensions.  A zero or negative component disables PBC
        along that axis.

    Returns
    -------
    np.ndarray, shape (3,)
    """
    p = np.array(point, dtype=float)
    r = np.asarray(ref, dtype=float)
    for dim in range(3):
        if box[dim] > 0:
            diff = p[dim] - r[dim]
            if abs(diff) > box[dim] / 2:
                p[dim] -= np.sign(diff) * box[dim]
    return p


# In[1098]:

def getLinesData(data):
    finalCluster = []
    attrs = []
    tags = []
    for i, cascade in enumerate(data):
        sorted_clusters = sorted(cascade['clusters'].keys())
        #print(i, cascade['id'])
        triads, pairs = makeLatticeGroups(cascade)
        for cid in sorted_clusters:
            if cascade['cluster_sizes'][cid] < 0: continue
            lines, pointLineMap, freeIs = getTriadLines(cascade, cid, triads)
            linesT, pointLineMapT = getThreshLines(cascade, cid, len(lines), pairs)
            extraVs = getExtraFreeVs(cascade, cid, pointLineMap, pointLineMapT)
            freeVs, extraVsMap = addCollinearToTriads(cascade, cid, lines, pointLineMap, linesT, pointLineMapT, extraVs)
            attrs.append(cookAttrs(cascade, cid, lines + linesT, freeIs, extraVs))
            allVs = list(freeVs) + list(extraVs)
            finalCluster.append({'lines':lines, 'linesT':linesT, 'pointsI':freeIs, 'pointsV':allVs})
            tags.append((i, cid))
    return finalCluster, tags, attrs

def getLinesDataOnly(data):
    finalCluster = []
    tags = []
    for i, cascade in enumerate(data):
        sorted_clusters = sorted(cascade['clusters'].keys())
        #print(i, cascade['id'])
        triads, pairs = makeLatticeGroups(cascade)
        for cid in sorted_clusters:
            if cascade['cluster_sizes'][cid] < 0: continue
            lines, pointLineMap, freeIs = getTriadLines(cascade, cid, triads)
            linesT, pointLineMapT = getThreshLines(cascade, cid, len(lines), pairs)
            extraVs = getExtraFreeVs(cascade, cid, pointLineMap, pointLineMapT)
            freeVs, extraVsMap = addCollinearToTriads(cascade, cid, lines, pointLineMap, linesT, pointLineMapT, extraVs)
            allVs = list(freeVs) + list(extraVs)
            finalCluster.append({'lines':lines, 'linesT':linesT, 'pointsI':freeIs, 'pointsV':allVs})   
            tags.append((i, cid))
    return finalCluster, tags

def linesForCascade(cascade, cid):
    finalCluster = []
    attrs = []
    tags = []
    if cascade['cluster_sizes'][cid] < 0: return None
    for line in lines:
      line['forceAlign'] = forceAlign(line['eq'], cascade=cascade)
    #linesT, pointLineMapT = getThreshLines(cascade, cid, len(lines), pairs)
    #extraVs = getExtraFreeVs(cascade, cid, pointLineMap, pointLineMapT)
    #freeVs, extraVsMap = addCollinearToTriads(cascade, cid, lines, pointLineMap, linesT, pointLineMapT, extraVs)
    #attrs.append(cookAttrs(cascade, cid, lines + linesT, freeIs, extraVs))
    #allVs = list(freeVs) + list(extraVs)
    return lines#, triads, pairs

def lineFeatsForCluster(cascade, cid, triads, pairs, vacancy_assoc_cfg=None):
    #triads, pairs = makeLatticeGroups(cascade)
    is_vacancy_cluster = cascade['cluster_sizes'][cid] < 0
    if is_vacancy_cluster:
        lines = []
        pointLineMap = {}
        freeIs = []
    else:
        lines, pointLineMap, freeIs = getTriadLines(cascade, cid, triads)
        for line in lines:
            line['forceAlign'] = forceAlign(line['eq'], cascade=cascade)
    linesT, pointLineMapT = getThreshLines(cascade, cid, len(lines), pairs)
    extraVs = getExtraFreeVs(cascade, cid, pointLineMap, pointLineMapT)
    freeVs, extraVsMap = addCollinearToTriads(cascade, cid, lines, pointLineMap, linesT, pointLineMapT, extraVs)
    if is_vacancy_cluster and str(cascade.get('structure', '')).lower() == 'fcc':
        # FCC: one line for every close-packed row that lacks an atom (see _build_vacancy_row_lines)
        lines, allVs = _build_vacancy_row_lines(cascade, cid)
    elif is_vacancy_cluster:
        _assign_surviving_vacancies_to_threshold_lines(cascade, cid, linesT, extraVs, vacancy_assoc_cfg)
        lines = _build_vacancy_triad_lines(cascade, cid, linesT)
        assigned_vacancies = {
            vac_idx
            for ln in lines
            for vac_idx in ln.get('extraVs', [])
        }
        free_vacancies = sorted(extraVs - assigned_vacancies)
        allVs = free_vacancies
        if HCP_VACANCY_A_ROWS and str(cascade.get('structure', '')).lower() == 'hcp':
            row_lines, row_free = _hcp_vacancy_a_row_lines(cascade, cid, len(assigned_vacancies))
            if row_lines is None and HCP_VACANCY_C_ROWS:
                row_lines, row_free = _hcp_vacancy_c_row_lines(cascade, cid, len(assigned_vacancies))
            if row_lines is not None:
                lines, allVs = row_lines, row_free
    else:
        allVs = list(freeVs) + list(extraVs)
    return {'allLines':lines+linesT, 'lines':lines, 'linesT':linesT, 'pointsI':freeIs, 'pointsV':allVs}


def _collect_threshold_family_points(line, linesT, side_index):
    """Collect side-specific local point indices from a threshold primitive and merged children."""
    points = set()
    stack = [line]
    visited = set()
    line_by_id = {ln['id']: ln for ln in linesT}
    while stack:
        cur = stack.pop()
        cur_id = cur.get('id')
        if cur_id in visited:
            continue
        visited.add(cur_id)
        if 'points' in cur and len(cur['points']) > side_index:
            points.add(cur['points'][side_index])
        children = cur.get('children', {}).get('lines', [])
        for _, child_id in children:
            if child_id in line_by_id:
                stack.append(line_by_id[child_id])
    return points


def _assign_surviving_vacancies_to_threshold_lines(cascade, cid, linesT, extraVs, vacancy_assoc_cfg=None):
    """
    Assign surviving vacancies to threshold primitives using:
    1) candidate screening by point-to-point distance (<= nn3) to either
       threshold vacancy-side or SIA-side points,
    2) line-to-point distance gating (<= nn1),
    3) angular gating (<= 25 deg),
    4) greedy closest-first assignment.
    """
    nn1, _, nn3 = get_nn_distances(cascade)
    assign_radius = nn3
    vacancy_assoc_cfg = vacancy_assoc_cfg or {}
    max_line_dist = min(nn1, float(vacancy_assoc_cfg.get('vac_assoc_line_dist_max', 1.30)))
    max_angle_deg = float(vacancy_assoc_cfg.get('vac_assoc_angle_max_deg', 25.0))
    followup_dist_multiplier = float(vacancy_assoc_cfg.get('vac_assoc_followup_dist_mult', 1.35))
    active_lines = [ln for ln in linesT if 'parent' not in ln and 'del' not in ln]
    if not active_lines:
        return
    coords = cascade['eigen_features'][cid]['coords']

    def _unit(v):
        arr = np.array(v, dtype=float)
        nrm = np.linalg.norm(arr)
        if nrm < 1e-12:
            return None
        return arr / nrm

    def _angle_between_deg(u, v):
        uu = _unit(u)
        vv = _unit(v)
        if uu is None or vv is None:
            return 0.0
        cosv = np.clip(abs(np.dot(uu, vv)), -1.0, 1.0)
        return float(np.degrees(np.arccos(cosv)))

    def _fit_eq_from_local_indices(local_indices, fallback_eq):
        uniq = sorted(set(local_indices))
        if len(uniq) < 2:
            return fallback_eq
        pts = [Point(cascade['coords'][cascade['clusters'][cid][i]][:3]) for i in uniq]
        return Line(pts)

    line_candidates = {}
    for ln in active_lines:
        ln['extraVs'] = []
        vac_side = _collect_threshold_family_points(ln, linesT, side_index=0)
        sia_side = _collect_threshold_family_points(ln, linesT, side_index=1)
        source_eq = _fit_eq_from_local_indices(vac_side, ln['eq'])
        source_dir = _unit(source_eq.t)
        line_candidates[ln['id']] = {
            'line': ln,
            'vac_side': vac_side,
            'sia_side': sia_side,
            'assigned': [],
            'current_eq': source_eq,
            'current_dir': source_dir if source_dir is not None else _unit(ln['eq'].t),
            'first_line_dist': None,
        }

    # Anchor positions and the radius gate do not change during greedy updates.
    # Cache eligible records once; retain the original scalar distance calculation,
    # candidate order, line fitting and tie-breaks exactly.
    eligible = {}
    for vac_idx in sorted(extraVs):
        vac_coord = np.array(coords[vac_idx], dtype=float)
        candidates = []
        for rec in line_candidates.values():
            anchors = set(rec['vac_side']) | set(rec['sia_side'])
            if not anchors:
                continue
            nearest_p2p = min(
                np.linalg.norm(vac_coord - np.array(coords[anchor], dtype=float))
                for anchor in anchors
            )
            if nearest_p2p > assign_radius:
                continue
            candidates.append(rec)
        eligible[vac_idx] = candidates

    # Greedy closest-first assignment with progressive line updates.
    pending = set(extraVs)
    while pending:
        best = None
        for vac_idx in sorted(pending):
            vac_point = Point(cascade['coords'][cascade['clusters'][cid][vac_idx]][:3])
            for rec in eligible[vac_idx]:
                ln = rec['line']
                line_dist = rec['current_eq'].distance_to(vac_point)
                if line_dist > max_line_dist:
                    continue
                if rec['first_line_dist'] is not None:
                    dynamic_cap = min(max_line_dist, rec['first_line_dist'] * followup_dist_multiplier)
                    if line_dist > dynamic_cap:
                        continue

                provisional_points = set(rec['vac_side']) | set(rec['assigned']) | {vac_idx}
                provisional_eq = _fit_eq_from_local_indices(provisional_points, rec['current_eq'])
                angle_deg = _angle_between_deg(rec['current_dir'], provisional_eq.t)
                if angle_deg > max_angle_deg:
                    continue

                candidate = (
                    float(line_dist),
                    int(ln['id']),
                    int(vac_idx),
                    rec,
                    provisional_eq,
                )
                if best is None or candidate[:3] < best[:3]:
                    best = candidate
        if best is None:
            break
        _, _, vac_idx, rec, provisional_eq = best
        rec['assigned'].append(vac_idx)
        if rec['first_line_dist'] is None:
            rec['first_line_dist'] = best[0]
        rec['current_eq'] = provisional_eq
        rec['current_dir'] = _unit(provisional_eq.t)
        pending.remove(vac_idx)

    for ln in active_lines:
        rec = line_candidates[ln['id']]
        ln['extraVs'] = sorted(set(rec['assigned']))


def _build_vacancy_triad_lines(cascade, cid, linesT):
    """
    Convert threshold primitives with assigned surviving vacancies into vacancy triad lines.
    Main line: vacancy side (threshold vacancies + assigned surviving vacancies).
    Sub-line: SIA side points from threshold family.
    """
    vac_lines = []
    coords = cascade['eigen_features'][cid]['coords']
    for src_line in linesT:
        if 'parent' in src_line or 'del' in src_line:
            continue
        assigned = sorted(set(src_line.get('extraVs', [])))
        if not assigned:
            continue
        vac_points = _collect_threshold_family_points(src_line, linesT, side_index=0)
        vac_points.update(assigned)
        sia_points = _collect_threshold_family_points(src_line, linesT, side_index=1)
        vac_list = sorted(vac_points, key=lambda idx: sum(coords[idx]))
        sia_list = sorted(sia_points, key=lambda idx: sum(coords[idx]))
        if len(vac_list) >= 2:
            main_eq = Line([Point(cascade['coords'][cascade['clusters'][cid][i]][:3]) for i in vac_list])
        elif len(vac_list) == 1 and len(sia_list) >= 1:
            p1 = Point(cascade['coords'][cascade['clusters'][cid][vac_list[0]]][:3])
            p2 = Point(cascade['coords'][cascade['clusters'][cid][sia_list[0]]][:3])
            main_eq = Line(p1, p2)
        else:
            main_eq = src_line['eq']
        sub_line = None
        if len(sia_list) >= 2:
            sub_eq = Line([Point(cascade['coords'][cascade['clusters'][cid][i]][:3]) for i in sia_list])
            sub_line = {
                'eq': sub_eq,
                'points': [(0.0, i) for i in sia_list],
                'angles': getSymmetricPlaneAngle(sub_eq),
            }
        vac_line = {
            'id': len(vac_lines),
            'eq': main_eq,
            'points': vac_list,
            'angles': getSymmetricPlaneAngle(main_eq),
            'mainPoints': [(0.0, i) for i in vac_list],
            'subLine': sub_line,
            'freeVs': [],
            'extraVs': assigned,
            'defectCount': len(assigned),
            'main_is_vacancy': True,
            'line_source': 'vac_triad',
            'source_threshold_line_id': src_line['id'],
        }
        vac_lines.append(vac_line)
    addForceAlignAndSort(cascade, cid, vac_lines, [])
    for ln in vac_lines:
        ln['defectCount'] = len(ln.get('extraVs', []))
    return vac_lines

# A displaced atom sits between two sites of its own close-packed row, half a spacing from each;
# the nearest site of a neighbouring row is 0.87 of a spacing away. ROW_LINK lies between the two.
# The two empty sites and the atom of a row are in line (180 deg at the atom). An atom of a faulted
# {111} layer, the Frank loop, stands in the middle of three empty sites instead, 120 deg apart at
# the atom and 0.58 of a spacing away. Measured on the Cu constructions: 110 to 130 deg on Frank
# sheets, a few up to 140 at temperature; 150 to 180 on rows, with a tail down to 135; 140 to 150
# on platelets that have only begun to close. ROW_STRAIGHT_DEG is where the Frank spread ends. A
# faulted sheet on which a few atoms pass is settled by the Frank jump (fcc_vacancy_frank).
# An atom with one empty site in reach (thrown by temperature at the end of a chain) is kept on
# the row when the step to that site is within ROW_ANGLE_DEG of a <110>.
# A lone vacancy takes the row direction of the rows beside it: neighbouring rows are 0.87 and 1.0
# spacings apart and the next ones 1.41 (ROW_BESIDE between), and a vacancy of the same platelet
# sits within one and a half spacings along the row (ROW_ALONG between 1.5 and 2.0).
# A direction is handed on only when ROW_SEEDS rows of the cluster show it with their own displaced
# atoms. On a faulted sheet or a tetrahedron at temperature one to three atoms pass the straightness
# test by chance (six of 65 at most on the Cu constructions, no more than three of them along one
# <110>); a platelet that has begun to close shows fifteen rows or more along its one direction.
ROW_LINK = 0.72
ROW_ANGLE_DEG = 25.0
ROW_STRAIGHT_DEG = 140.0
ROW_BESIDE = 1.2
ROW_ALONG = 1.75
ROW_SEEDS = 4
FCC_ROWS = np.array([[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]], float) / math.sqrt(2.0)


def _hcp_a_rows(cascade):
    """Unit vectors of the three close-packed <11-20> rows of an HCP record, or None."""
    from .lines_misc import get_parent_table
    table = get_parent_table(cascade)
    if table is None or '<c>' not in table.parents:
        return None
    c = np.asarray(table.parents['<c>'], float)
    rows = []
    for name, v in table.parents.items():
        if name == '<c>':
            continue
        u = np.asarray(v, float) - c
        n = float(np.linalg.norm(u))
        if n > 0 and not any(abs(float(u @ r)) / n > 0.99 for r in rows):
            rows.append(u / n)
    return np.array(rows, float) if len(rows) == 3 else None


# HCP prismatic <a> vacancy platelets: rows along <11-20> that each lack one atom, read as in FCC. The pair
# path above gives a line only where a displaced atom pairs with a surviving vacancy, which on a 2 nm loop
# (44 vacancies, Zr) is 9 of 44 rows although 42 rows carry displaced atoms: the loop was lost. The row
# reading replaces the pair lines when at least HCP_VACANCY_A_ROWS_MIN rows show the <a> direction with their
# own displaced atoms, nearly all rows with displaced atoms share one <11-20> (HCP_VACANCY_A_ROWS_SHARE) and
# the rows place more surviving vacancies than the pair lines did. Other clusters keep the pair lines.
# In HCP the atom between two empty sites of a basal row does not stay on the row: the atoms of the layers above
# and below stand over one side of the row's mid-point, and the atom bows to the other side, towards the empty
# basal hollow, by 0.2 to 0.3 of a spacing (Zr, 2 nm loop at 0 K: angle at the atom 117 to 135 deg, where an FCC
# row has 150 to 180). HCP_VACANCY_A_ROWS_STRAIGHT_DEG is therefore lower than ROW_STRAIGHT_DEG; an atom at the
# hollow itself (120 deg, three sites equally near) can take any of the three <11-20>, and the share test below
# is what separates a platelet of rows, with one direction, from a faulted basal patch, with three. Once the
# platelet's direction is known the rows are read again along that direction alone, so that an atom at the
# hollow goes to its own row (2 nm loop at 300 K: 25 rows along the Burgers vector and 12 along another <11-20>
# on the first reading).
# The rows with displaced atoms must also be the bulk of the cluster (HCP_VACANCY_A_ROWS_BULK of its surviving
# vacancies; 0.65 to 0.99 on the <a> platelets of 1.5 to 5 nm, 0.06 on a 5 nm basal vacancy disc as built, where
# 29 atoms of 452 vacancies pass by chance, 16 of them along one <11-20>).
# Where most atoms stand at the hollow the first reading cannot find the direction: each such atom takes one
# of the three <11-20> by chance and the share falls to that of a basal patch (2 nm vacancy loop 5 A from an
# interstitial loop at 300 K: 13, 11 and 10 rows, share 0.38, while on the atoms 91 % of its rows are closed
# along the Burgers vector; a relaxed 5 nm basal disc: 0.35 to 0.37). The cluster is then read along each
# <11-20> alone. A platelet of rows shows more rows with their own atoms along its direction than along the
# other two; a basal patch shows the same number along all three. Rows along the leading direction over the
# mean of the other two, all Zr and Ti vacancy controls: 1.38 or more on the <a> platelets of 1.5 to 5 nm
# (90 clusters), 1.01 to 1.13 on the relaxed basal and c+a discs, 1.24 on a 5 nm basal disc as built. Clusters
# with a clear leading direction that are not such platelets (c+a discs early in the minimisation, a void)
# have rows on 0.08 to 0.22 of their surviving vacancies and fail HCP_VACANCY_A_ROWS_BULK; the platelets have
# 0.61 to 1.00.
HCP_VACANCY_A_ROWS = True
HCP_VACANCY_A_ROWS_MIN = 8
HCP_VACANCY_A_ROWS_SHARE = 0.6
HCP_VACANCY_A_ROWS_BULK = 0.3
HCP_VACANCY_A_ROWS_STRAIGHT_DEG = 105.0
HCP_VACANCY_A_ROWS_LEAD = 1.25
# The same reading along [0001] for a basal platelet that lacks one atom per [0001] row (two basal layers, a
# <c> vacancy loop): sites of a row are c apart, the rows beside one are 0.58 a and 1.0 a away, and the two
# layers of the platelet put the vacancies of neighbouring rows c/2 apart along the row. Tried when the <a>
# reading does not apply. A platelet whose rows have not closed has no displaced atom and gives no line: it is
# a flat void (Zr, 2 and 3 nm, where the rows reopen on relaxation to a gap of 1.98 c).
HCP_VACANCY_C_ROWS = True
HCP_VACANCY_C_ROWS_BESIDE_A = 1.2
HCP_VACANCY_C_ROWS_ALONG_C = 1.0
HCP_VACANCY_C_COLUMN_A = 0.29      # half the distance to the next [0001] column (0.58 a)
HCP_VACANCY_C_GAP_C = 1.25         # two empty sites in a row with no atom between are c apart


def _hcp_c_row(cascade):
    """Unit vector and length of the [0001] row of an HCP record, or (None, None)."""
    from .lines_misc import get_parent_table
    table = get_parent_table(cascade)
    if table is None or '<c>' not in table.parents:
        return None, None
    c = np.asarray(table.parents['<c>'], float)
    n = float(np.linalg.norm(c))
    return (c / n, n) if n > 0 else (None, None)


def _hcp_vacancy_a_row_lines(cascade, cid, placed_before):
    """(lines, free vacancies) of an HCP vacancy cluster read as <11-20> rows, or (None, None) when the
    cluster is not a platelet of such rows (see HCP_VACANCY_A_ROWS)."""
    units = _hcp_a_rows(cascade)
    if units is None:
        return None, None
    return _hcp_vacancy_rows(cascade, cid, placed_before, units, {})


def _hcp_vacancy_c_row_lines(cascade, cid, placed_before):
    """(lines, free vacancies) of an HCP vacancy cluster read as [0001] rows, or (None, None) when the
    cluster is not a platelet of such rows (see HCP_VACANCY_C_ROWS)."""
    unit, c = _hcp_c_row(cascade)
    if unit is None:
        return None, None
    lines, free = _hcp_vacancy_c_columns(cascade, cid, unit, c)
    own = sum(1 for ln in lines if ln.get('row_atoms', 0) > 0)
    survivors = sum(1 for g in cascade['clusters'][cid] if cascade['coords'][g][3] == 0 and cascade['coords'][g][5] == 1)
    if own < HCP_VACANCY_A_ROWS_MIN or own < HCP_VACANCY_A_ROWS_BULK * survivors:
        return None, None
    placed = len({v for ln in lines for v in ln.get('extraVs', [])})
    if placed <= placed_before:
        return None, None
    return lines, free


def _empty_sites(site_z, atom_z):
    """Which sites of a row stay empty when its atoms are given to sites in order with the least total
    displacement. site_z, atom_z: sorted positions along the row, more sites than atoms. Returns site indices."""
    m, n = len(site_z), len(atom_z)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, :] = 0.0
    for i in range(1, n + 1):
        for j in range(i, m + 1):
            cost[i, j] = min(cost[i, j - 1], cost[i - 1, j - 1] + abs(atom_z[i - 1] - site_z[j - 1]))
    empty, i, j = [], n, m
    while j > 0:
        if i > 0 and cost[i, j] == cost[i - 1, j - 1] + abs(atom_z[i - 1] - site_z[j - 1]) and not (cost[i, j] == cost[i, j - 1] and j > i):
            i, j = i - 1, j - 1
        else:
            empty.append(j - 1)
            j -= 1
    return sorted(empty)


def _hcp_vacancy_c_columns(cascade, cid, unit, c):
    """Vacancy lines of an HCP cluster along [0001]: one for every [0001] column that lacks atoms.

    Unlike a close-packed <11-20> row, a [0001] column has no site of another column near its mid-points (the
    next columns are 0.58 a away), so every empty site and displaced atom of the cluster belongs to the column
    it stands on, within HCP_VACANCY_C_COLUMN_A * a sideways. In a periodic cell the atoms of a column through
    a loop stand off their sites over many spacings, on both sides of the missing atom and towards it, so the
    chain of empty sites and displaced atoms is long and temperature breaks and shifts it. Per column, pieces
    closer than HCP_VACANCY_C_GAP_C * c along the column are one stretch; sites minus atoms is what the
    stretch lacks; and the atoms are given to the sites in order with the least total displacement: the sites
    left over are where the atoms are missing, and the line is placed there. A stretch without displaced atoms
    (the row has not closed) gives a line only next to stretches that have them, as in the row reading.
    Returns (lines, free surviving vacancies).
    """
    a = float(cascade['lat_param'])
    members = cascade['clusters'][cid]
    rows = [cascade['coords'][g] for g in members]
    X = np.array([r[:3] for r in rows], float)
    box = np.asarray(cascade.get('box', [0, 0, 0]), float)
    if len(X) and np.all(box > 0):
        X = X[0] + ((X - X[0] + box / 2.0) % box - box / 2.0)
    is_atom = np.array([r[3] == 1 for r in rows], bool)
    surviving = np.array([r[5] == 1 for r in rows], bool)
    sites, atoms = np.flatnonzero(~is_atom), np.flatnonzero(is_atom & ~surviving)
    if not len(sites):
        return [], []
    z = X @ unit
    side = X - np.outer(z, unit)
    # columns: the empty sites stand on the lattice, so single linkage at a fraction of the column distance
    tol = HCP_VACANCY_C_COLUMN_A * a
    tree = NearestNeighbors(radius=0.5 * tol).fit(side[sites])
    parent = list(range(len(sites)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for k, found in enumerate(tree.radius_neighbors(side[sites], return_distance=False)):
        for j in found:
            parent[find(int(j))] = find(k)
    column_of = np.array([find(k) for k in range(len(sites))])
    columns = {}
    for k, col in enumerate(column_of):
        columns.setdefault(int(col), ([], []))[0].append(int(sites[k]))
    if len(atoms):
        dist, near = NearestNeighbors(n_neighbors=1).fit(side[sites]).kneighbors(side[atoms])
        for atom, d, k in zip(atoms, dist[:, 0], near[:, 0]):
            if d <= tol:
                columns[int(column_of[k])][1].append(int(atom))

    directed, lone = [], []        # (place, empty sites of the stretch, its atoms, atoms lacking)
    for col in sorted(columns):
        mine, theirs = columns[col]
        order = sorted(mine + theirs, key=lambda i: (float(z[i]), i))
        stretch = [order[0]]
        stretches = []
        for i in order[1:]:
            if z[i] - z[stretch[-1]] > HCP_VACANCY_C_GAP_C * c:
                stretches.append(stretch)
                stretch = []
            stretch.append(i)
        stretches.append(stretch)
        for stretch in stretches:
            ss = [i for i in stretch if not is_atom[i]]
            aa = [i for i in stretch if is_atom[i]]
            if len(ss) <= len(aa):
                continue
            if not aa:
                lone.extend(i for i in ss if surviving[i])
                continue
            empty = _empty_sites([float(z[i]) for i in ss], [float(z[i]) for i in aa])
            middle = float(np.mean([z[ss[k]] for k in empty]))
            place = min((ss[k] for k in empty), key=lambda i: (round(abs(float(z[i]) - middle), 6), i))
            directed.append((place, sorted(ss), sorted(aa), len(ss) - len(aa)))
    pending, grown = sorted(lone), True
    handing = list(directed) if len(directed) >= ROW_SEEDS else []
    while pending and grown and handing:
        grown = False
        P = X[[row[0] for row in handing]]
        still, added = [], []
        for i in pending:
            step = X[i] - P
            along = step @ unit
            off = np.linalg.norm(step - np.outer(along, unit), axis=1)
            ok = (off <= HCP_VACANCY_C_ROWS_BESIDE_A * a) & (off > 0.25 * a) & (np.abs(along) <= HCP_VACANCY_C_ROWS_ALONG_C * c)
            if not ok.any():
                still.append(i)
                continue
            added.append((i, [i], [], 1))
        if added:
            directed.extend(added)
            handing.extend(added)
            grown = True
        pending = still

    coords = cascade['eigen_features'][cid]['coords']
    lines = []
    for place, mine, theirs, lacking in sorted(directed, key=lambda row: row[0]):
        eq = Line(Point(X[place]), Point(X[place] + c * unit))
        sub_line = None
        if len(theirs) >= 2:
            sub_eq = Line([Point(X[i]) for i in theirs])
            sub_line = {'eq': sub_eq, 'points': [(0.0, i) for i in sorted(theirs, key=lambda i: sum(coords[i]))],
                        'angles': getSymmetricPlaneAngle(sub_eq)}
        lines.append({
            'id': len(lines), 'eq': eq, 'points': mine, 'angles': getSymmetricPlaneAngle(eq),
            'mainPoints': [(0.0, place)], 'subLine': sub_line, 'freeVs': [],
            'extraVs': [i for i in mine if surviving[i]] or [place],
            'defectCount': lacking, 'main_is_vacancy': True, 'line_source': 'vac_triad',
            'row_sites': len(mine), 'row_atoms': len(theirs),
        })
    addForceAlignAndSort(cascade, cid, lines, [])
    for ln in lines:
        ln['defectCount'] = ln['row_sites'] - ln['row_atoms']
    return lines, pending


def _hcp_vacancy_rows(cascade, cid, placed_before, units, scales):
    lines, free = _build_vacancy_row_lines(cascade, cid, row_units=units, aligned_only=True,
                                           straight_deg=HCP_VACANCY_A_ROWS_STRAIGHT_DEG, **scales)
    own = [ln for ln in lines if ln.get('row_atoms', 0) > 0]
    if len(own) < HCP_VACANCY_A_ROWS_MIN:
        return None, None
    variants = Counter(tuple(int(i) for i in (ln.get('forceAlign') or {}).get('type4_canonical', ())) for ln in own)
    leading, n = variants.most_common(1)[0]
    survivors = sum(1 for g in cascade['clusters'][cid] if cascade['coords'][g][3] == 0 and cascade['coords'][g][5] == 1)
    if n < HCP_VACANCY_A_ROWS_MIN or n < HCP_VACANCY_A_ROWS_SHARE * len(own) or n < HCP_VACANCY_A_ROWS_BULK * survivors:
        if len(units) != 3:
            return None, None
        # no direction on the first reading: each <11-20> alone (see HCP_VACANCY_A_ROWS_LEAD)
        alone = [_build_vacancy_row_lines(cascade, cid, row_units=unit[None, :], aligned_only=True,
                                          straight_deg=HCP_VACANCY_A_ROWS_STRAIGHT_DEG, **scales) for unit in units]
        counts = sorted(((sum(ln.get('row_atoms', 0) > 0 for ln in found[0]), -k) for k, found in enumerate(alone)),
                        reverse=True)
        n = counts[0][0]
        if (n < HCP_VACANCY_A_ROWS_MIN or n < HCP_VACANCY_A_ROWS_BULK * survivors
                or n < HCP_VACANCY_A_ROWS_LEAD * 0.5 * (counts[1][0] + counts[2][0])):
            return None, None
        lines, free = alone[-counts[0][1]]
    elif len(units) > 1:
        # Second reading along the platelet's direction alone. Always done: an atom at the hollow can also tie
        # its row to the next one on the first reading, and two rows read as one chain would count as one
        # missing atom.
        direction = next(np.asarray(ln['eq'].t, float) for ln in own
                         if tuple(int(i) for i in (ln.get('forceAlign') or {}).get('type4_canonical', ())) == leading)
        unit = units[int(np.argmax(np.abs(units @ direction)))]
        lines, free = _build_vacancy_row_lines(cascade, cid, row_units=unit[None, :], aligned_only=True,
                                               straight_deg=HCP_VACANCY_A_ROWS_STRAIGHT_DEG, **scales)
        if sum(ln.get('row_atoms', 0) > 0 for ln in lines) < HCP_VACANCY_A_ROWS_MIN:
            return None, None
    placed = len({v for ln in lines for v in ln.get('extraVs', [])})
    if placed <= placed_before:
        return None, None
    return lines, free


def _build_vacancy_row_lines(cascade, cid, row_units=None, aligned_only=False, straight_deg=None,
                             spacing=None, beside=None, along_reach=None):
    """Vacancy lines of a cluster: one for every close-packed row that has lost an atom.

    row_units: the close-packed row directions (default: the six FCC <110>; the HCP caller passes the three
    <11-20>). aligned_only: a displaced atom between two empty sites counts only when the two sites lie along
    one of row_units; needed in HCP, where the step to a site of the next basal layer is as short as the row
    spacing and is not a row of a prismatic <a> platelet. straight_deg: the least angle at the atom between
    its two sites (default ROW_STRAIGHT_DEG). spacing: the distance between sites of a row (default the nearest
    neighbour distance; c for the HCP [0001] rows). beside, along_reach: how far a vacancy without a displaced
    atom may be from a measured row, sideways and along it, to take its direction (default ROW_BESIDE and
    ROW_ALONG spacings).

    A prismatic vacancy loop is a platelet of <110> rows that each lack one atom, as an
    interstitial loop is a platelet of rows with one atom too many. Where the row closes up, the
    atoms beside the gap stand near the middle between two sites, so the threshold analysis
    reports the row as a chain of empty sites and displaced atoms, vacancy - atom - vacancy - ...,
    and temperature moves that chain along the row and makes it longer without changing what it
    holds: sites minus atoms is the number of atoms the row lacks. Which of its vacancies AnuVikar
    calls surviving is arbitrary and is not used.

    Chains: a displaced atom is linked to the two empty sites within ROW_LINK of a spacing that
    it stands between in a straight line (an atom in the middle of three empty sites belongs to a
    faulted layer and is left out). A chain with more sites than atoms is a vacancy row; equal numbers are
    atoms thrown by temperature. A vacancy with no displaced atom (the outer rows of a loop, where
    the closing is below AnuVikar's threshold) takes the direction of the vacancy rows beside it,
    when at least ROW_SEEDS rows of the cluster show that direction with their own atoms; with
    none beside it, it stays a free vacancy. Each row gives one line along the ideal <110>
    through the empty site nearest the middle of its chain: that site is the row's place in the
    platelet whatever the temperature. Returns (lines, free surviving vacancies).
    """
    nn1 = get_nn_distances(cascade)[0] if spacing is None else float(spacing)
    beside = ROW_BESIDE * nn1 if beside is None else float(beside)
    along_reach = ROW_ALONG * nn1 if along_reach is None else float(along_reach)
    FCC_ROWS = globals()['FCC_ROWS'] if row_units is None else np.asarray(row_units, float)
    members = cascade['clusters'][cid]
    rows = [cascade['coords'][g] for g in members]
    X = np.array([r[:3] for r in rows], float)
    box = np.asarray(cascade.get('box', [0, 0, 0]), float)
    if len(X) and np.all(box > 0):
        X = X[0] + ((X - X[0] + box / 2.0) % box - box / 2.0)
    is_atom = np.array([r[3] == 1 for r in rows], bool)
    surviving = np.array([r[5] == 1 for r in rows], bool)
    sites, atoms = np.flatnonzero(~is_atom), np.flatnonzero(is_atom & ~surviving)
    if not len(sites):
        return [], []
    parent = list(range(len(X)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    votes = {}
    cos_min = math.cos(math.radians(ROW_ANGLE_DEG))
    cos_straight = math.cos(math.radians(ROW_STRAIGHT_DEG if straight_deg is None else straight_deg))
    if len(atoms):
        near = NearestNeighbors(radius=ROW_LINK * nn1).fit(X[sites])
        for atom, found in zip(atoms, near.radius_neighbors(X[atoms], return_distance=False)):
            found = sites[np.sort(found)]
            steps = X[found] - X[atom]
            unit = steps / np.maximum(np.linalg.norm(steps, axis=1), 1e-12)[:, None]
            if len(found) >= 2:
                # between two empty sites of one row: the straightest pair, if it is straight
                turn = unit @ unit.T
                if aligned_only:
                    # only pairs of sites that lie along one of the rows compete
                    span = X[found][None, :, :] - X[found][:, None, :]
                    length = np.maximum(np.linalg.norm(span, axis=2), 1e-12)
                    on_row = np.abs(span @ FCC_ROWS.T).max(axis=2) >= cos_min * length
                    turn = np.where(on_row, turn, 2.0)
                i, j = np.unravel_index(int(np.argmin(turn)), turn.shape)
                if turn[i, j] > cos_straight:
                    continue
                keep, along = (i, j), np.abs(FCC_ROWS @ (X[found[j]] - X[found[i]]))
            else:
                keep, along = range(len(found)), (np.abs(FCC_ROWS @ unit[0]) if len(found) else np.zeros(len(FCC_ROWS)))
                if along.max() < cos_min:
                    continue
            for k in keep:
                votes[(int(atom), int(found[k]))] = int(along.argmax())
                parent[find(int(atom))] = find(int(found[k]))
    chains = {}
    for i in list(sites) + list(atoms):
        chains.setdefault(find(int(i)), []).append(int(i))
    variant_of = {}
    for (atom, site), variant in votes.items():
        variant_of.setdefault(find(atom), []).append(variant)

    # (row direction, site that places the row, its empty sites, its atoms, atoms lacking)
    directed, lone = [], []
    for root, chain in sorted(chains.items()):
        mine = [i for i in chain if not is_atom[i]]
        theirs = [i for i in chain if is_atom[i]]
        if len(mine) <= len(theirs):
            continue
        if not theirs:
            lone.extend(i for i in mine if surviving[i])
            continue
        variant = Counter(variant_of[root]).most_common(1)[0][0]
        middle = X[chain].mean(axis=0)
        place = min(mine, key=lambda i: (round(float(np.linalg.norm(X[i] - middle)), 6), i))
        directed.append((variant, place, sorted(mine), sorted(theirs), len(mine) - len(theirs)))
    measured = Counter(row[0] for row in directed)
    handing = [row for row in directed if measured[row[0]] >= ROW_SEEDS]
    pending, grown = sorted(lone), True
    while pending and grown and handing:
        grown = False
        P = X[[row[1] for row in handing]]
        D = FCC_ROWS[[row[0] for row in handing]]
        still, added = [], []
        for i in pending:
            step = X[i] - P
            along = np.einsum('ij,ij->i', step, D)
            off = np.linalg.norm(step - along[:, None] * D, axis=1)
            ok = (off <= beside) & (off > 0.25 * nn1) & (np.abs(along) <= along_reach)
            if not ok.any():
                still.append(i)
                continue
            variant = Counter(int(v) for v in np.asarray([row[0] for row in handing])[ok]).most_common(1)[0][0]
            added.append((variant, i, [i], [], 1))
        if added:
            directed.extend(added)
            handing.extend(added)
            grown = True
        pending = still

    coords = cascade['eigen_features'][cid]['coords']
    lines = []
    for variant, place, mine, theirs, lacking in sorted(directed, key=lambda row: row[1]):
        direction = FCC_ROWS[variant]
        eq = Line(Point(X[place]), Point(X[place] + nn1 * direction))
        sub_line = None
        if len(theirs) >= 2:
            sub_eq = Line([Point(X[i]) for i in theirs])
            sub_line = {'eq': sub_eq, 'points': [(0.0, i) for i in sorted(theirs, key=lambda i: sum(coords[i]))],
                        'angles': getSymmetricPlaneAngle(sub_eq)}
        lines.append({
            'id': len(lines), 'eq': eq, 'points': mine, 'angles': getSymmetricPlaneAngle(eq),
            'mainPoints': [(0.0, place)], 'subLine': sub_line, 'freeVs': [],
            'extraVs': [i for i in mine if surviving[i]] or [place],
            'defectCount': lacking, 'main_is_vacancy': True, 'line_source': 'vac_triad',
            'row_sites': len(mine), 'row_atoms': len(theirs),
        })
    addForceAlignAndSort(cascade, cid, lines, [])
    for ln in lines:
        ln['defectCount'] = ln['row_sites'] - ln['row_atoms']
    return lines, pending


def getAllAttrs(finalCluster, tags, cascades):
    attrs = []    
    for x, (tcas, tcid) in zip(finalCluster, tags):
        #print(tcas, tcid)
        attrs.append(cookAttrs(cascades[tcas], tcid, x['lines'] + x['linesT'], x['pointsI'], x['pointsV']))
    return attrs

def getAllHistAttrs(attrs, tags, cascades):
    maxAttrs = cookMaxAttrs(attrs)
    histAttrs = []
    for x, (tcas, _) in zip(attrs, tags):
        nnDistBins = cookNNBins(cascades[tcas]['lat_param']) ## Make it take max for last bin edge
        histAttrs.append(cookHistAttrs(x, maxAttrs, nnDistBins))
    return histAttrs

def addLinesData(data, finalClusters, tags):
    for lineC, (tcas, tcid) in zip(finalClusters, tags):
        di = {'lines':[], 'linesT':[], 'pointsI':lineC['pointsI'], 'pointsV': lineC['pointsV']}
        #print(lineC)
        for line in lineC['lines']:
            if 'parent' in line or 'del' in line: continue
            sub = []
            if line['subLine']: sub = [x[1] for x in line['subLine']['points']]
            di['lines'].append({
                'main': [x[1] for x in line['mainPoints']],
                'sub': sub,
                'orient': line['forceAlign']['dir'],
                'forceAlign': line['forceAlign'],
                'lineSource': line.get('line_source', 'triad'),
                'defectCount': line.get('defectCount', 0),
            })
        for line in lineC['linesT']:
            if 'parent' in line or 'del' in line: continue
            di['linesT'].append({
                'main': [x[1] for x in line['mainPoints']],
                'orient': line['forceAlign']['dir'],
                'forceAlign': line['forceAlign'],
                'lineSource': line.get('line_source', 'threshold'),
                'defectCount': line.get('defectCount', 0),
            })
        data[tcas]['features'][tcid]['lines'] = di

def getLineFeat(lineC, clusterLi):
    di = {'lines':[], 'linesT':[], 'pointsI':[clusterLi[x] for x in lineC['pointsI']], 'pointsV': [clusterLi[x] for x in lineC['pointsV']]}
    for line in lineC['lines']:
        if 'parent' in line or 'del' in line: continue
        sub = []
        if line['subLine']: sub = [clusterLi[x[1]] for x in line['subLine']['points']]
        di['lines'].append({
            'main': [clusterLi[x[1]] for x in line['mainPoints']],
            'sub': sub,
            'orient': line['forceAlign']['dir'],
            'forceAlign': line['forceAlign'],
            'lineSource': line.get('line_source', 'triad'),
            'defectCount': line.get('defectCount', 0),
        })
    for line in lineC['linesT']:
        if 'parent' in line or 'del' in line: continue
        di['linesT'].append({
            'main': [clusterLi[x[1]] for x in line['mainPoints']],
            'orient': line['forceAlign']['dir'],
            'forceAlign': line['forceAlign'],
            'lineSource': line.get('line_source', 'threshold'),
            'defectCount': line.get('defectCount', 0),
        })
    return di

# In[1235]:



stdPlanes = [Plane(Point(0.0,0.0,0.0), Point(0.0, 2.0, 5.0), Point(0.0, 4.0, 9.0)),
             Plane(Point(0.0,0.0,0.0), Point(1.0, 0.0, 4.0), Point(4.0, 0.0, 5.0)),
             Plane(Point(0.0,0.0,0.0), Point(1.0, 2.0, 0.0), Point(3.0, 4.0, 0.0))]
def getSymmetricPlaneAngle(line):
    res = []
    for x in stdPlanes:
        res.append(x.angle_to(line))
    return res

def getSymmetricPlaneAngleOld(line):
    res = [0.0, 0.0, 0.0]
    for i, x in enumerate(line.t):
        j = i + 1 if i < 2 else 0
        angle = 0.0
        if abs(line.t[j]) > 0.0: angle = abs(angular_unit*math.atan(line.t[i] / line.t[j]))
        if angle > 45: angle = 90 - angle
        res[i] = angle
    return res

def _forceAlign_legacy(line):
    """Legacy forceAlign for reference - use lines_misc.forceAlign instead."""
    angleTol = 18
    milErrTol = 0.20
    milErrTotTol = 0.35
    subP = (line.r - line.r2)
    divP = max(abs(subP))
    if divP == 0.0:
      return {"type": (0,0,0), 'type1': (0,0,0), 'dir': (0.0, 0.0), 'eq':line, 'angles': (0.0,0.0), 'err': (False, 0.0, 0.0, 0.0)}
    milBasic = subP/divP
    milBasicAbs = abs(milBasic)
    # method 1
    milErrSum = 0.0
    milErrMax = 0.0    
    milErrList = []
    milMult = 1
    perfect = False
    for milMult in range(1, 3):
        curMilAbs = milBasicAbs * milMult      
        milErrList = abs(curMilAbs - np.rint(curMilAbs))
        milErrSum = sum(milErrList)
        milErrMax = max(milErrList)
        #print(milMult, milErrList)        
        if milErrMax < (milErrTol / milMult) and milErrSum < (milErrTotTol / milMult):
            perfect = True
            break
    #print(milErrList)
    if not perfect:
        milErrOne = sum(abs(milBasicAbs - np.rint(milBasicAbs)))
        if milErrOne < milErrSum * 2:
            milErr = milErrOne
            milMult = 1
    #print(milErr, milErrList)
    milFamOne = canonicalize_miller_type1(milBasic, apply_gcd=True, apply_rint=True)
    milDir = np.rint(milBasic * milMult)
    milFam = canonicalize_miller_type1(milDir, apply_gcd=True)
    milFamSigned = canonicalize_miller(milDir, apply_gcd=True)
    p1 = Point(line.r)
    pMil = Point(p1.r - milDir)
    if abs2(p1.r - pMil.r) > 0.0001: 
      lineN = Line(p1, pMil)
      angles = [0.0, 0.0, 0.0]
      angErr = line.angle_to(lineN)
    else:
      #print("Error in force align")
      lineN = line
      angles = 0.0
      angErr = 0.0
    rawDir = tuple(map(lambda x: round(x,2), sorted(abs(milBasic))[:-1]))
    return {"type": milFam, 'type1': milFamOne, 'typeSigned': milFamSigned, 'dir': rawDir, 'eq':lineN, 'angles': angles, 'err': (perfect, milErrSum, milErrMax, angErr)}

# In[1104]:

# In[1106]:


"""
- in all neighbouring points, check if in a line and add line only if angle is less
- 
"""

def lineDist(a, b):
    angleBetween = a['eq'].angle_to(b['eq'])
    return (angleBetween, a['eq'].distance_to(Point(b['eq'].r)), a['eq'].distance_to(Point(b['eq'].r2)))

def addLine(line, otherLine, dist):
    if 'children' not in line: 
        line['children'] = {'lines':[]}
    line['children']['lines'].append((dist, otherLine['id']))
    if 'parent' not in otherLine:
        otherLine['parent'] = []
    otherLine['parent'].append((dist, line['id']))

def addForceAlignAndSort(cascade, cid, lines, linesT):
    sortPointsHelper = lambda a: sum(cascade['eigen_features'][cid]['coords'][a[1]])
    for line in lines:
        if 'parent' in line: continue
        line['mainPoints'].sort(key=sortPointsHelper)        
        if line['subLine'] and not line.get('main_is_vacancy', False):
            line['forceAlign'] = forceAlign(line['subLine']['eq'], cascade=cascade)
            line['subLine']['forceAlign'] = line['forceAlign']
            line['subLine']['points'].sort(key=sortPointsHelper)
        else:
            line['forceAlign'] = forceAlign(line['eq'], cascade=cascade)
            if line['subLine']:
                line['subLine']['forceAlign'] = forceAlign(line['subLine']['eq'], cascade=cascade)
                line['subLine']['points'].sort(key=sortPointsHelper)
    for line in linesT:
        if 'parent' in line: continue
        line['mainPoints'].sort(key=sortPointsHelper)        
        line['forceAlign'] = forceAlign(line['eq'], cascade=cascade)
    # TODO what if a line's neighbours are added while that line is not added?
    # possibly add Vs that don't add to subline to freeVs and points to the line?


"""
TODO
Finds if there is a free vacancy,
if other prob-vacancies around it and that vacancy forms a line that is either at an angle > eps or
at a distance if yes creates a sub line.
"""

def findSubLine(cascade, cid, line, vacsOrig):
    # TODO, continue with probP vacs with dist > threshold are more than 2
    #distTol = 0.20
    vacs = list(reversed(sorted(vacsOrig)))
    #if vacs[1][0] < distTol: return None
    mainPIndex = vacs[0][1]
    #mainP = cascade['eigen_features'][cid]['coords'][mainPIndex]
    mainPReal = cascade['coords'][cascade['clusters'][cid][mainPIndex]][:3]
    otherP = vacs[1][1]
    otherPReal = cascade['coords'][cascade['clusters'][cid][otherP]][:3]
    err = vacs[0][0]#line['vacErr'][1]
    err += vacs[1][0]
    box = cascade.get('box', [0, 0, 0])
    otherPUnwrapped = _pbc_unwrap_point(mainPReal, otherPReal, box)
    if abs2(np.array(mainPReal) - np.array(otherPUnwrapped)) < 0.00001: return None
    subLine = Line(Point(mainPReal), Point(otherPUnwrapped))
    subLinePs = list()    
    subLinePs.append((0.0, mainPIndex))
    subLinePs.append((0.0, otherP))
    #if line['id'] == 11: print (vacs, subLinePs)
    for mainDist, index in vacs[2:]:
        curPoint = cascade['coords'][cascade['clusters'][cid][index]][:3]
        curDist = subLine.distance_to(Point(curPoint))
        #if line['id'] == 13: print (index, mainDist, curDist)
        if (curDist < mainDist):
            subLinePs.append((curDist, index))
            err += (mainDist - curDist)
    angles = getSymmetricPlaneAngle(subLine)
    angleErr = line['eq'].angle_to(subLine)
    if angleErr > 15 and len(subLinePs) <= 2:
        return None
    #if line['id'] == 13: print(subLinePs)
    return {'eq': subLine, 'points': subLinePs, 'angles':angles, 'err': [angleErr, err]}
# %%

def pair_join_reach(cascade):
    """Largest distance between two site-atom pairs that may join into one line: they must be first neighbours.

    Cubic structures keep the lattice parameter (BCC: first shell 0.87 a, second shell a). In HCP the lattice
    parameter is itself a first-shell distance, and the out-of-plane neighbour at sqrt(a^2/3 + c^2/4) equals a at
    the ideal c/a, so the bound a cuts the first shell in two. HCP uses the midpoint between the first shell and
    the second, sqrt(4a^2/3 + c^2/4).
    """
    a = float(cascade['lat_param'])
    if str(cascade.get('structure', '')).lower() != 'hcp':
        return a
    c = cascade.get('lat_c') or (cascade.get('lattice_params') or {}).get('c') or a * np.sqrt(8.0 / 3.0)
    c = float(c)
    first = max(a, float(np.sqrt(a * a / 3.0 + c * c / 4.0)))
    second = float(np.sqrt(4.0 * a * a / 3.0 + c * c / 4.0))
    return 0.5 * (first + second)


def addCollinearToThresh(cascade, cid, lines, coordIndexMap, linesT, coordIndexMapT, nn, extraVs, extraVsMap):
    angleTol = 18
    # The HCP reach is used in interstitial clusters only: there it joins pairs of one string and no contour
    # depends on it. In a vacancy cluster the lines are built from these pairs, so the reach decides the contours;
    # that case keeps the lattice parameter until it has been studied on its own.
    interstitial = cascade.get('cluster_sizes', {}).get(cid, 0) > 0
    distTol = [0.8, pair_join_reach(cascade) if interstitial else cascade['lat_param']]
    # different criterion for there are only vac and interstitial. intersitial
    # can be slightly shifted in whatever angle so we can not consider that two
    # t-line as one line based on distance from the line subtended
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
            #if (line['id'] == 10): print(curNeigh)
            for neighIndex in curNeigh:
                neighIndex = int(neighIndex)
                if neighIndex in coordIndexMapT:
                    otherLine = linesT[coordIndexMapT[neighIndex]- len(lines)]
                    #print(neighIndex, line['id'])
                    #dist = lineDist(line, otherLine)
                    angleBetween = line['eq'].angle_to(otherLine['eq'])
                    dist = line['eq'].distance_to(Point(otherLine['eq'].r))
                    vacDist = Point(line['eq'].r).distance_to(Point(otherLine['eq'].r))
                    if angleBetween < angleTol and dist < distTol[0] and vacDist < distTol[1]:
                        addLine(line, otherLine, vacDist)
                        nextPointsToLook.append(cascade['eigen_features'][cid]['coords'][neighIndex]) # TODO check index to add or something else
                        for y in otherLine['points']:
                            coordIndexMapT[y] = line['id']
                            coordIndexMapT.pop(y, None)
                        # add to error                                              
                elif neighIndex in extraVs:
                    coordNeighIndex = cascade['coords'][cascade['clusters'][cid][neighIndex]][:3]
                    vac_anchor = cascade['coords'][cascade['clusters'][cid][line['points'][0]]][:3]
                    dist = np.linalg.norm(np.array(coordNeighIndex) - np.array(vac_anchor))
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
        #line['mainPoints'].sort(key=sortPointsHelper)        
        #line['forceAlign'] = forceAlign(line['eq'])
    # TODO what if a line's neighbours are added while that line is not added?
    # possibly add Vs that don't add to subline to freeVs and points to the line?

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
        # PBC-unwrap all mainPoints relative to the first before fitting
        box = cascade.get('box', [0, 0, 0])
        mp_coords_raw = [cascade['coords'][cascade['clusters'][cid][x[1]]][:3] for x in line['mainPoints']]
        ref = mp_coords_raw[0]
        mp_coords = [Point(ref)] + [Point(_pbc_unwrap_point(ref, c, box)) for c in mp_coords_raw[1:]]
        line['eq'] = Line(mp_coords)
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
                            if cMap == coordIndexMap: coordIndexMapT.pop(y, None)
                        line['mainPoints'].append((interstitialDist, otherLine['points'][1]))
                        if line['subLine']:
                            line['subLine']['points'].append((vacDist, otherLine['points'][0]))
                        else:
                            line['mainPoints'].append((vacDist, otherLine['points'][0]))
                            # add to error                                              
            pointsToLookNeighs = nextPointsToLook
    return

def addExtraV(line, neighIndex, dist):
    distTol = 0.70
    if 'extraVs' not in line: line['extraVs'] = set()
    line['extraVs'].add(neighIndex)
    #line['extraVs'][neighIndex] = (dist < distTol, dist)

def removeExtraV(line, neighIndex):
    line['extraVs'].remove(neighIndex)
    #line['extraVs'].pop(neighIndex)
    
def calcSize(lines, linesT):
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

def addCollinearToTriads(cascade, cid, lines, coordIndexMap, linesT, coordIndexMapT, extraVs):
    latConst = cascade['lat_param']
    angleTol = [15, 27]
    distTolErr = 0.10
    distTol = [0.30 + distTolErr, 0.50 + distTolErr, 0.70 + (distTolErr * 2)]#latConst * 0.3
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
                        # not ignoring probable points which might be farther
                    elif y in coordIndexMapT: 
                        IgnoreNeighs.update(linesT[coordIndexMapT[y] - len(lines)]['points'])
                        # not ignoring probable points which might be farther
                    else:
                        IgnoreNeighs.add(y)
            nextPointsToLook = []
            #if (line['id'] == 10): (curNeigh)
            for neighIndex in curNeigh:
                neighIndex = int(neighIndex)
                if neighIndex in coordIndexMap:
                    otherLine = lines[coordIndexMap[neighIndex]]
                    if 'children' in otherLine: continue
                    #(neighIndex, line['id'])
                    dist = lineDist(line, otherLine)
                    if (dist[0] < angleTol[0] and (dist[1] < distTol[0] or dist[2] < distTol[0])):
                        dist = dist[1] + dist[2]
                        addLine(line, otherLine, dist)
                        nextPointsToLook.append(cascade['eigen_features'][cid]['coords'][neighIndex]) # TODO check index to add or something else
                        for y in otherLine['points']:
                            coordIndexMap[y] = line['id']
                        if not isCheckSubLine: isCheckSubLine = otherLine['isVac'] != 2
                        subLineVacs.append((dist, otherLine['points'][1]))
                elif neighIndex in coordIndexMapT:
                    otherLine = linesT[coordIndexMapT[neighIndex]- len(lines)]
                    #(neighIndex, line['id'])
                    dist = lineDist(line, otherLine)
                    if (dist[0] < angleTol[1] and (dist[1] < distTol[1] and dist[2] < distTol[1])):
                        #if (line['id'] == 1 and otherLine['id'] == 36): print("first", otherLine['id'], dist)
                        totalDist = dist[1] + dist[2]
                        addLine(line, otherLine, totalDist)
                        nextPointsToLook.append(cascade['eigen_features'][cid]['coords'][neighIndex]) # TODO check index to add or something else
                        for y in otherLine['points']:
                            coordIndexMap[y] = line['id']
                            coordIndexMapT.pop(y, None)
                        subLineVacs.append((dist[0], otherLine['points'][0]))
                        if dist[0] > distTol[0]: isCheckSubLine = True
                    else:
                        interstitialDist = line['eq'].distance_to(Point(otherLine['eq'].r2))
                        #if line['id'] == 1 and otherLine['id'] == 36:  print("check-2", otherLine['eq'].r2, interstitialDist)
                        if interstitialDist < distTol[2]: # interstitial inline
                            #if line['id'] == 1 and otherLine['id'] == 36:  print("second", otherLine['eq'].r2, interstitialDist)
                            probableLines[otherLine['points'][0]] = (otherLine['id'], interstitialDist)
                            nextPointsToLook.append(cascade['eigen_features'][cid]['coords'][otherLine['points'][1]])
                            isCheckSubLine = True
                            vacDist = line['eq'].distance_to(Point(otherLine['eq'].r))
                            subLineVacs.append((vacDist, otherLine['points'][0]))
                        # add to error                                              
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
            #if line['id'] == 13:  print(subLine)
            if subLine:
                #subLine['forceAlign'] = forceAlign(subLine['eq'])
                #subLine['points'].sort(key=sortPointsHelper)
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
        #line['mainPoints'].sort(key=sortPointsHelper)        
        #line['forceAlign'] = forceAlign(line['eq'])
    addCollinearToThresh(cascade, cid, lines, coordIndexMap, linesT, coordIndexMapT, nn, extraVs, extraVsMap)
    addCollinearToTriadsAgain(cascade, cid, lines, coordIndexMap, linesT, coordIndexMapT)
    addForceAlignAndSort(cascade, cid, lines, linesT)
    calcSize(lines, linesT)
    return allFreeVs, extraVsMap
    # TODO what if a line's neighbours are added while that line is not added?
    # possibly add Vs that don't add to subline to freeVs and points to the line?

def getThreshLines(cascade, cid, startingIndex, pairs):
    lines = []
    coordIndexMap = {}
    cluster_local_index = {gidx: lidx for lidx, gidx in enumerate(cascade['clusters'][cid])}
    for cCoordIndex, coordIndex in enumerate(cascade['clusters'][cid]):
        if cascade['coords'][coordIndex][5] == 1: continue
        if coordIndex not in pairs: continue
        otherIndex = pairs[coordIndex]
        cCoordIndex2 = cluster_local_index.get(otherIndex)
        if cCoordIndex2 is None:
            continue
        #if cascade['coords'][coordIndex][3] == 0 or cascade['coords'][coordIndex][5] == 0: continue
        #coordIndex = cascade['clusters'][cid][cCoordIndex]
        p1 = Point(cascade['coords'][coordIndex][:3])
        box = cascade.get('box', [0, 0, 0])
        p2_raw = cascade['coords'][otherIndex][:3]
        p2 = Point(_pbc_unwrap_point(p1.r, p2_raw, box))
        line = Line(p1, p2)
        angles = getSymmetricPlaneAngle(line)
        includedPoints = [cCoordIndex2, cCoordIndex]
        coordIndexMap[cCoordIndex] = len(lines) + startingIndex
        coordIndexMap[cCoordIndex2] = len(lines) + startingIndex
        curLine = {'id': len(lines) + startingIndex, 'eq':line, 'points':includedPoints, 'angles':angles}
        lines.append(curLine)
    return lines, coordIndexMap


# In[1105]:


# not using currently
def getSymmetricCosineAngle(line):
    res = [0.0, 0.0, 0.0]    
    for i, x in enumerate(line.t):
        angle = abs(angular_unit*math.acos(x))
        if angle > 90: angle = 90 - angle
        if angle > 45: angle = abs(90 - angle)
        res[i] = angle
    return res

"""
triads represent dumbbells while pairs represent annihilated lattice-site and
atom pairs that may be collinear to a dumbbell (crowdion-like).

IMPORTANT ENCODING NOTE:
- `cascade['co_defects']` contains cumulative *end* indices of groups,
  not explicit member lists.
- We reconstruct each group as a half-open segment [pre, cur).
  - len == 2 -> pair: (vac, atom)
  - len >= 3 -> triad-like: (vac, atom, surviving-atom)
"""
def makeLatticeGroups(cascade):
    triads = {}
    pairs = {}
    pre = 0
    for cur in cascade['co_defects']:
        # Segment boundaries are reconstructed incrementally using `pre`.
        if (cur - pre) == 2:
            pairs[pre + 1] = pre
        elif (cur - pre) > 2:
            triads[pre + 2] = (pre, pre + 1)
        pre = cur
    return triads, pairs

def getPointDefectLines(cascade, triads, pairs):
    pointDefectLines = []
    for coordIndex, coord in enumerate(cascade['coords']):
      # Default path: only process defects NOT assigned to a cluster.
      # Exception: include small interstitial clusters (abs(size) <= 6),
      # which are skipped by dislocation-line processing and would otherwise
      # lose orientation in output.
      if coord[4] != -1:
        ckey = str(coord[4])
        csz = cascade.get('cluster_sizes', {}).get(ckey, cascade.get('cluster_sizes', {}).get(coord[4], 0))
        if not (csz > 0 and abs(csz) <= 6):
            continue
      if coordIndex in triads:
        vacIndex = triads[coordIndex][0]
        secAtomIndex =  triads[coordIndex][1]
        secIndex = secAtomIndex
        points = [coordIndex, vacIndex, secAtomIndex]
      elif coordIndex in pairs:
        vacIndex = pairs[coordIndex]
        secIndex = vacIndex
        points = [coordIndex, vacIndex]
      else:
        if cascade['coords'][coordIndex][3] == 1 and cascade['coords'][coordIndex][5] == 1:
            pass # error shouldn't happen by definition of triads and -1 tag TODO log warning.
        continue
      p1 = Point(coord[:3])
      box = cascade.get('box', [0, 0, 0])
      p2 = Point(_pbc_unwrap_point(p1.r, cascade['coords'][secIndex][:3], box))
      line = Line(p1, p2)
      fa = forceAlign(line, cascade=cascade)
      pointDefectLines.append((points, fa))
    return pointDefectLines


def getTriadLines(cascade, cid, triads):
    lines = []
    coordIndexMap = {}
    probablePoints = {}
    if cascade['cluster_sizes'][cid] < 0: return lines, coordIndexMap, probablePoints
    dumbbellPairSurviveIs = triads
    #dumbbellPairSurviveIs = set([triads[key][1] for key in triads])
    #dumbbellPairIs = set([triads[key][0] for x in triads]) + dumbbellPairSurviveIs
    cvmap = {x: i for i, x in enumerate(cascade['clusters'][cid]) if cascade['coords'][x][3] == 0}
    freeIs = []
    for cCoordIndex, coordIndex in enumerate(cascade['clusters'][cid]):
        #if cascade['coords'][coordIndex][3] == 0 or cascade['coords'][coordIndex][5] == 0: continue
        if coordIndex not in dumbbellPairSurviveIs: 
            if cascade['coords'][coordIndex][3] == 1 and cascade['coords'][coordIndex][5] == 1:
                freeIs.append(cCoordIndex)
            continue
        p1 = Point(cascade['coords'][coordIndex][:3])
        # PBC-unwrap p2 relative to p1 so the Line direction is correct
        # when dumbbell atoms straddle a periodic boundary.
        box = cascade.get('box', [0, 0, 0])
        p2_raw = cascade['coords'][triads[coordIndex][1]][:3]
        p2 = Point(_pbc_unwrap_point(p1.r, p2_raw, box))
        line = Line(p1, p2)
        angles = getSymmetricPlaneAngle(line)
        vacIndex = triads[coordIndex][0]
        if vacIndex not in cvmap:
          continue
        vacClusterIndex = cvmap[vacIndex]
        vac_raw = cascade['coords'][vacIndex][:3]
        latticeSite = Point(_pbc_unwrap_point(p1.r, vac_raw, box))
        line1 = Line(p1, latticeSite)
        line2 = Line(p2, latticeSite)
        vacAngle = abs(line1.angle_to(line2))
        includedPoints = [cCoordIndex, vacClusterIndex, cCoordIndex - 1]
        for pindex in includedPoints:
            coordIndexMap[pindex] = len(lines)
        isVac = 2
        if vacAngle < 18:
            #coordIndexMap[vacClusterIndex] = len(lines)
            isVac = 2
        elif vacAngle < 25:
            isVac = 1
        else:
            isVac = 0
        vacDist = line.distance_to(latticeSite)
        curLine = {'id': len(lines), 'eq':line, 'points':includedPoints, 'angles':angles, 'isVac': isVac, 'vacErr': (vacAngle, vacDist)}
        lines.append(curLine) #({[line1, line2]})
    return lines, coordIndexMap, freeIs#, probablePoints, freeVs

def getExtraFreeVs(cascade, cid, coordIndexMap, coordIndexMapT):
    extraVs = set()
    is_vacancy_cluster = cascade['cluster_sizes'][cid] < 0
    from .row_assignment import ca_rows_reassigned
    confirmed_ca_rows = (cascade.get('structure', '').lower() == 'hcp'
                         and ca_rows_reassigned(cascade))
    for cCoordIndex, coordIndex in enumerate(cascade['clusters'][cid]):
        if cCoordIndex in coordIndexMap or cCoordIndex in coordIndexMapT:
            continue
        if cascade['coords'][coordIndex][3] != 0:
            continue
        if (is_vacancy_cluster or confirmed_ca_rows) and cascade['coords'][coordIndex][5] != 1:
            continue
        extraVs.add(cCoordIndex)
    return extraVs
