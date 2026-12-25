"""Split the surviving interstitials of one HCP cluster into flat sheets.

A large HCP interstitial cluster is often several flat sheets of atoms on different planes, not one loop. One
contour on one plane cannot follow such a cluster; each sheet needs its own segment on its own fitted plane.
The loop stage uses this separation to propose contours. A coherent full-parent population can also
be tested as one continuous cut using its measured atom excess and member-row geometry.

The rule:
  1. link graph: atoms closer than HCP_SHEET_LINK_A * a are neighbours;
  2. every free atom is tried as a seed: least-squares plane through the free atoms within HCP_SHEET_SEED_A * a
     of it, then repeat {the linked set of free atoms within the core tolerance of the plane that holds most of
     the current set; refit} until the set stops changing;
  3. the largest set found is a sheet if it has HCP_SHEET_MIN_ATOMS atoms or more (equal size: the thinner
     set); its atoms are taken out; back to 2;
  4. clean-up, one pass: an atom goes to the linked sheet whose plane is nearest, if within the core tolerance;
     each sheet keeps its largest linked piece;
  5. adoption: a leftover atom linked to a sheet joins it if it lies within HCP_SHEET_ADOPT_C * c of the sheet's
     plane (nearest plane wins). The plane stays as fitted to the core atoms of steps 2 to 4.
Atoms in no sheet stay unassigned (label -1). No random numbers: the same sheets on every run.

Positions must be unwrapped by the caller (no periodic images inside one cluster).
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

HCP_SHEET_CORE_C = 0.375     # core half-thickness of a sheet, in units of c (3c/8)
HCP_SHEET_ADOPT_C = 0.5      # adoption half-thickness, in units of c (one basal step)
HCP_SHEET_LINK_A = 2.5       # link distance, in units of a
HCP_SHEET_SEED_A = 3.0       # seed neighbourhood, in units of a
HCP_SHEET_MIN_ATOMS = 8      # smallest sheet (core atoms); 10 loses the third facet of Zr Pos.75keV.58 cl 284
_MIN_ROW_WIDTH = 0.3         # rms in-plane width (A) below which a set is a single row and has no plane
# Parallel sheets stacked on each other are one platelet. Which atom of a crowded row counts as the surviving
# interstitial moves along the row at temperature, so the survivors of one loop spread over neighbouring planes
# one lattice step apart (a 5 nm <a> loop at 300 K: three parallel sets of 154, 65 and 47 atoms, 3 A apart, the
# small ones inside the footprint of the large one). Two sheets are merged when their normals agree within
# HCP_SHEET_STACK_ANGLE and at least HCP_SHEET_STACK_COVER of the atoms of the smaller are within
# HCP_SHEET_STACK_C * c of the plane of the larger and have an atom of the larger within
# HCP_SHEET_STACK_REACH_A * a in the plane. The plane of a small set inside a thick platelet is poorly fixed
# (67 atoms of a 5 nm <c> loop at 300 K: 21 deg from the 353 others, 0.4 c off, all inside their footprint), so
# the angle is a loose bound and the test is on the atoms: a facet that leaves the platelet fails it.
HCP_SHEET_STACK = True
HCP_SHEET_STACK_ANGLE = 30.0
HCP_SHEET_STACK_C = 1.1
HCP_SHEET_STACK_REACH_A = 1.25
HCP_SHEET_STACK_COVER = 0.8


def fit_plane(points):
    """Least-squares plane: centroid, unit normal (z >= 0), rms extents (long, short, thickness)."""
    points = np.asarray(points, float)
    centre = points.mean(0)
    _, s, vt = np.linalg.svd(points - centre, full_matrices=False)
    normal = vt[2] if vt[2][2] >= 0 else -vt[2]
    return centre, normal, s / np.sqrt(len(points))


def _components(adj, mask):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return idx, np.zeros(0, int)
    return idx, connected_components(adj[idx][:, idx], directed=False)[1]


def _grow(P, adj, free, start, tol):
    """From the atom set `start`: linked free atoms within tol of the fitted plane, refit, until stable."""
    S = np.asarray(start)
    seen = set()
    for _ in range(40):
        if len(S) < 3:
            return None
        centre, normal, s = fit_plane(P[S])
        if s[1] < _MIN_ROW_WIDTH:
            return None
        inl = free & (np.abs((P - centre) @ normal) <= tol)
        idx, lab = _components(adj, inl)
        in_s = np.isin(idx, S)
        if not in_s.any():
            return None
        S = idx[lab == np.bincount(lab[in_s], minlength=lab.max() + 1).argmax()]
        key = S.tobytes()
        if key in seen:
            break
        seen.add(key)
    return S if len(S) >= 3 else None


def _nearest_linked_sheet(P, adj, label, planes, i, tol):
    nb = adj.indices[adj.indptr[i]:adj.indptr[i + 1]]
    cand = [(abs(float((P[i] - planes[s][0]) @ planes[s][1])), s) for s in set(label[nb]) - {-1}]
    cand = [x for x in cand if x[0] <= tol]
    return min(cand)[1] if cand else None


def _clean(P, adj, label, tol, min_atoms):
    ids = [s for s in np.unique(label) if s >= 0]
    planes = {s: fit_plane(P[label == s])[:2] for s in ids}
    new = label.copy()
    for i in range(len(P)):
        s = _nearest_linked_sheet(P, adj, label, planes, i, tol)
        if s is not None:
            new[i] = s
    for s in ids:
        idx, lab = _components(adj, new == s)
        if len(idx) == 0:
            continue
        keep = np.bincount(lab).argmax()
        new[idx[lab != keep]] = -1
        if (lab == keep).sum() < min_atoms:
            new[idx] = -1
    return new


def _adopt(P, adj, label, tol_adopt):
    ids = [s for s in np.unique(label) if s >= 0]
    planes = {s: fit_plane(P[label == s])[:2] for s in ids}
    label = label.copy()
    while True:
        new = {}
        for i in np.where(label < 0)[0]:
            s = _nearest_linked_sheet(P, adj, label, planes, i, tol_adopt)
            if s is not None:
                new[i] = s
        if not new:
            return label
        for i, s in new.items():
            label[i] = s


def _merge_stacked(P, label, core, a, c):
    """Merge parallel, overlapping sheets stacked within one lattice step (see HCP_SHEET_STACK).
    Returns the new labels and, per merged sheet, the mask of the atoms its plane is fitted to."""
    label = label.copy()
    plane_of = {}
    cos_min = np.cos(np.radians(HCP_SHEET_STACK_ANGLE))
    changed = True
    while changed:
        changed = False
        ids = sorted((s for s in np.unique(label) if s >= 0), key=lambda s: (-(label == s).sum(), s))
        for i_pos, i in enumerate(ids):
            mi = label == i
            fit_i = mi & core & plane_of.get(i, np.ones(len(P), bool))
            if fit_i.sum() < 3:
                continue
            ci, ni, _ = fit_plane(P[fit_i])
            e1 = np.cross(ni, [1.0, 0.0, 0.0] if abs(ni[0]) < 0.9 else [0.0, 1.0, 0.0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(ni, e1)
            tree = cKDTree(np.c_[(P[mi] - ci) @ e1, (P[mi] - ci) @ e2])
            for j in ids[i_pos + 1:]:
                mj = label == j
                fit_j = mj & core & plane_of.get(j, np.ones(len(P), bool))
                if fit_j.sum() < 3:
                    continue
                _, nj, _ = fit_plane(P[fit_j])
                if abs(float(ni @ nj)) < cos_min:
                    continue
                d = P[mj] - ci
                dist = tree.query(np.c_[d @ e1, d @ e2])[0]
                inside = (np.abs(d @ ni) <= HCP_SHEET_STACK_C * c) & (dist <= HCP_SHEET_STACK_REACH_A * a)
                if inside.mean() < HCP_SHEET_STACK_COVER:
                    continue
                plane_of[i] = fit_i
                plane_of.pop(j, None)
                label[mj] = i
                changed = True
                break
            if changed:
                break
    return label, plane_of


def split_sheets(points, a, c, core_c=HCP_SHEET_CORE_C, adopt_c=HCP_SHEET_ADOPT_C, link_a=HCP_SHEET_LINK_A,
                 seed_a=HCP_SHEET_SEED_A, min_atoms=HCP_SHEET_MIN_ATOMS):
    """Separate the atoms of one cluster into flat sheets.

    points: (N, 3) unwrapped positions in A; a, c: lattice constants in A.
    Returns a dict:
      'labels': (N,) int, sheet number per atom, -1 for an atom in no sheet; sheets are numbered from 0,
                largest first;
      'core':   (N,) bool, True for the atoms a sheet's plane is fitted to, False for adopted or unassigned ones;
      'sheets': one dict per sheet: 'indices' (all its atoms), 'core_indices', 'centre', 'normal' (unit, z >= 0),
                'extents' (rms long, short, thickness of the core atoms, A).
    """
    P = np.asarray(points, float).reshape(-1, 3)
    N = len(P)
    out = -np.ones(N, int)
    core = np.zeros(N, bool)
    if N < min_atoms:
        return {'labels': out, 'core': core, 'sheets': []}
    tol, link, seed_r = core_c * c, link_a * a, seed_a * a
    tree = cKDTree(P)
    pr = tree.query_pairs(link, output_type='ndarray')
    adj = coo_matrix((np.ones(2 * len(pr)), (np.r_[pr[:, 0], pr[:, 1]], np.r_[pr[:, 1], pr[:, 0]])),
                     shape=(N, N)).tocsr()
    near = tree.query_ball_point(P, seed_r)
    free = np.ones(N, bool)
    label = -np.ones(N, int)
    k = 0
    while free.sum() >= min_atoms:
        best, best_t, done = None, None, set()
        for i in np.where(free)[0]:
            start = np.array([j for j in near[i] if free[j]])
            key = start.tobytes()
            if key in done:
                continue
            done.add(key)
            S = _grow(P, adj, free, start, tol)
            if S is None or len(S) < min_atoms or (best is not None and len(S) < len(best)):
                continue
            t = fit_plane(P[S])[2][2]
            if best is None or len(S) > len(best) or t < best_t:
                best, best_t = S, t
        if best is None:
            break
        label[best] = k
        free[best] = False
        k += 1
    if k:
        label = _clean(P, adj, label, tol, min_atoms)
    core = label >= 0
    if k and adopt_c and adopt_c > core_c:
        label = _adopt(P, adj, label, adopt_c * c)
    plane_of = {}
    if k and HCP_SHEET_STACK:
        label, plane_of = _merge_stacked(P, label, core, a, c)
    ids = [s for s in np.unique(label) if s >= 0]
    ids.sort(key=lambda s: (-(label == s).sum(), s))
    sheets = []
    for new, s in enumerate(ids):
        members = np.where(label == s)[0]
        # a merged sheet keeps the plane of its largest part
        core_members = members[core[members] & plane_of.get(s, np.ones(N, bool))[members]]
        centre, normal, extents = fit_plane(P[core_members])
        out[members] = new
        sheets.append({'indices': members, 'core_indices': core_members, 'centre': centre, 'normal': normal,
                       'extents': extents})
    return {'labels': out, 'core': core, 'sheets': sheets}
