"""HCP: one extra basal layer or two? Half-step contours that are one-layer c/2+p loops.

The half-steps h_k = 1/6<20-23> = c/2 + p are the A->B interlayer bonds and the Burgers vector of a loop that
holds ONE extra basal layer (an I1 Frank loop): one layer has no perfect vector. A two-layer loop (<c+a>, <c>)
also reads half-steps, because its rows zigzag through the bonds, so the reading mix cannot tell the two apart.
The heights of the readings can. A reading sits on a bond, between two basal layers:
  * one extra layer: the bonds below and above it, TWO bond levels c/2 apart;
  * two extra layers: THREE bond levels spanning c.
So a contour is two-layer where its readings have another reading of the cluster in the same basal column
(within R_COL in x, y) about c higher or lower (|dz - c| <= DZ_C_TOL): ``stack`` = the share of the contour's
readings with such a partner (a partner that the contour partition put into another contour still counts).
Partners about c/2 away (``stack_half``) are the two bonds of one layer and decide nothing. Decision, for an
interstitial contour with >= MIN_HALF half-step readings that make >= MIN_HALF_SHARE of its readings:
    stack >= STACK_TWO  -> two_layer   (unchanged)
    stack <= STACK_ONE  -> one_layer
    otherwise           -> unresolved  (unchanged)
A one-layer contour's patches are the connected sets of readings of one half-step class on one plane (linked
within PATCH_XY in x, y and c/2 + PATCH_DZ_EXTRA in z, so both bonds of the layer join); patches of >= MIN_PATCH
readings count. If they hold less than MIN_PATCH_COVER of the half-step readings the contour is
``one_layer_fragmented`` and unchanged. Patches of one half-step class: the contour keeps its outline and is
relabelled to that half-step (a loop without a node carries one Burgers vector along its whole line).

Patches of two or more classes (SPLIT_MODE 'domains'): the contour keeps its outline and becomes one composite
divided among its half-step domains (``partition_outline``). Every point of the outline and of its inside where a
patch reading lies within DOMAIN_REACH goes to the class whose patch readings give it the largest Gaussian vote
(width DOMAIN_SIGMA): the read partition. A rim piece carries the half-step h_k of the domain it bounds. A
division between two domains carries h_i - h_j: c/2 cancels, so it is p where the two half-steps are 60 deg apart
and <a> where they are 120 deg apart (180 deg: two p steps, no single line). At a point where the rim changes
domain, h_i = h_j + (h_i - h_j): the division starts there.
Version 2.3 (EXTEND_TO_RIM): where no patch reading lies within reach, each point goes to the nearest domain, the
distance measured inside the outline, so every division runs on through the unread area to the rim and every rim
piece carries a half-step; the node on an unread rim stretch is where the extended division meets it. Pieces
drawn this way are marked ``extended`` (no robustness: nothing was read there). An unread rim stretch whose
neighbours on both sides carry one half-step, and that no extended division meets, carries it as ``carried``
(no node). Version 2.2 (EXTEND_TO_RIM False) left unread rim between two different half-steps unassigned.
Version 2.4 (SHEET_GAP, 10 Dec 2026): the domains are read on one plane only where the patches lie on one sheet.
Patches whose heights, sorted, leave a gap of more than SHEET_GAP * c with no patch between are on separate one-layer
sheets (the 3 nm Zr c+a loop at both minima: two sheets about 21 A apart, read before as one contour at their mean
height, with divisions between domains of different sheets). Each sheet becomes its own contour (the caller's
builder, basal plane at the sheet's height, the sheet's own lines) and is divided among its own half-step domains
as above, or relabelled to its one half-step. An inclined one-layer loop (terraces one layer apart) keeps one
sheet: its patch heights step by c/2 to c. Over the Zr controls the gaps are under c, or 2.94 to 2.98 c (the four
3 nm c+a states that split).
Robustness of the read pieces: rebuilds with PARTITION_DROP of the patch readings dropped. The record replaces
the contour's Burgers label and is undone exactly. SPLIT_MODE 'patches' keeps version 2.1: each patch its own
contour (the caller's builder, basal plane at the patch height), the replaced contour kept in
``cascade['hcp_layer_patches']['replaced']``.

Vacancy contours are measured but never changed (``not_tested_vacancy``): a two-layer vacancy loop reads one
half-step class in a single sheet, the bonds between its two missing layers, exactly as a one-layer vacancy
loop does, so the field cannot tell them apart.

The atom budget (9 Dec 2026). The column test fails on a one-layer loop that stands inclined to the basal plane:
it is a staircase of basal terraces one layer apart, the upper bond of one terrace and the lower bond of the next
are c apart within one column, and the stack share reads two layers (transformed Zr <c> loops at 31 to 43 deg:
0.47). The atoms decide such a case. A loop of translation b on a contour of area vector A holds |A.b| / omega
atoms (omega the atomic volume): a contour read as a c or c+a parent needs that many, a one-layer loop on the same
contour max_k |A.h_k| / omega, half of it on a basal contour. The contour's own surviving interstitials (``n_sia``)
rule out the two-layer reading in two cases (``_too_few_atoms``): they are under half the two-layer count; or the
two counts differ by a quarter or more and the atoms lie nearer the one-layer count (on a basal contour: under
three quarters of the two-layer count; on a contour whose plane holds its c+a vector the two-layer count is zero
and any atoms speak for one layer). The contour is then one layer whatever the stack share (rule
``atom_budget``). Where the two counts are within a quarter of each other (steep contours) the count cannot tell
them apart and only the first case applies. Where the column test itself reads one layer but
the patches hold under MIN_PATCH_COVER of the readings, the contour kept its c or c+a label
(``one_layer_fragmented``); with too few atoms for that label it now takes the half-step of its patches;
relaxed two-layer <c> and <c+a> loops hold 0.87 to 1.08 of the two-layer count, the inclined one-layer loops read
as <c+a> 0.28 to 0.52. A contour without a c or c+a parent label has no two-layer count and is not tested this way.

Every tested contour carries its decision in ``loop['layer_patches']``. ``undo_layer_patches`` restores the
record exactly, so a saved record can be replayed with other thresholds (``replay_record``).

Calibration (8 Dec 2026): constructed one-layer loops (C2P controls: above A and above B, interstitial, as
built, minimised and at 300 K) read stack 0.000 in every state; two one-layer loops stacked on adjacent planes
read 0.69 as built. Relaxed benchmark two-layer loops whose columns read no fault at the atom level read
0.40-0.88. Zr MA3 cascade windows: interstitial contours whose atom columns read one I1 fault read 0-0.33.
"""
import collections
import copy
import math

import numpy as np

from .parent_directions import HALF_STEP_4IDX, HALF_STEP_BURGERS_TYPE, line_reading

VERSION = 'hcp_layer_patches 2.4 (2026-12-10)'
R_COL = 2.5           # A: same basal column (admits the one-bond in-plane offset a/sqrt3 = 1.85 A, not a)
DZ_C_TOL = 1.0        # A: a partner at |dz - c| <= DZ_C_TOL is a third bond level (two extra layers)
DZ_HALF_TOL = 0.7     # A: |dz - c/2| <= DZ_HALF_TOL, the other bond of the same layer (information only)
DZ_ANY = 2.0          # A: any partner at |dz| >= DZ_ANY (version 1's measure, information only)
STACK_TWO = 0.35
STACK_ONE = 0.15
MIN_HALF = 4
MIN_HALF_SHARE = 0.5
MIN_PATCH = 3
PATCH_XY = 7.0        # A: readings of one patch link within ~2a in plane
PATCH_DZ_EXTRA = 0.6  # A: ... and within c/2 + this along c (both bonds of the layer)
MIN_PATCH_COVER = 0.5
TEST_LOOP_TYPES = ('interstitial',)
SKIP_BURGERS = ('1/3<11-20>',)
PATCH_NAME = 'c/2+p, one layer'
TESTED = ('one_layer', 'two_layer', 'unresolved', 'one_layer_no_patch', 'one_layer_fragmented')
# 2.2: one outline divided among its half-step domains
SPLIT_MODE = 'domains'         # 'domains' (2.2) or 'patches' (2.1: each patch its own contour)
DOMAIN_SIGMA = 3.2             # A: width of one patch reading's Gaussian vote (about a)
DOMAIN_REACH = PATCH_XY        # A: a point belongs to a domain only with a patch reading this close (in plane)
RASTER = 0.5                   # A: step of the inside raster (coarsened to keep RASTER_MAX_CELLS)
RASTER_MAX_CELLS = 1000000
DIVISION_SIMPLIFY = 1.0        # A: largest departure of a drawn division from the raster boundary
DIVISION_MIN = 1.0             # A: shorter division pieces are raster corners, not lines
END_SNAP = 1.5                 # A: a division end this close to the outline is put on it
PARTITION_JACKKNIFE = 8        # rebuilds with PARTITION_DROP of the patch readings dropped
PARTITION_DROP = 0.10
PARTITION_HOLD = 1.5           # A: a division point holds in a rebuild when both its domains lie this close
EXTEND_TO_RIM = True           # 2.3: divisions run on through unread area to the rim (False: 2.2)
EVIDENCE_MIN = 1.5             # A: a shorter stretch of rim or division takes the evidence (read or not) around it
SHEET_GAP = 2.5                # c: patch heights further apart than this, with no patch between, are separate sheets
DOMAINS_NAME = 'c/2+p, one layer, half-step domains'
DOMAINS_STATEMENT = ('One extra basal layer whose half-step changes across the contour. The outline is the contour '
                     'as drawn; each part of it and of its inside belongs to the half-step class whose patch readings '
                     'give it the largest Gaussian vote, where a patch reading lies within reach. Where none does, '
                     'each point goes to the nearest domain, measured inside the outline, so every division runs on '
                     'to the rim; those pieces are marked extended. A rim piece carries the half-step of the domain '
                     'it bounds (c/2+p); a division between two domains carries the difference of their half-steps: '
                     'p at 60 deg, <a> at 120 deg. No circuit.')
COMPOSITE_LABEL = '||#'        # the composite marker of composite_caps
STALE_BURGERS = ('burgers_vector', 'burgers_magnitude', 'burgers_coeff', 'burgers_confidence', 'burgers_candidates',
                 'character_analysis')
KEPT_FIELDS = ('burgers_type', 'burgers_name', 'parent_resultant', 'orient_full', 'orient', 'burgers_method',
               'composite') + STALE_BURGERS


def params():
    return dict(r_col=R_COL, dz_c_tol=DZ_C_TOL, dz_half_tol=DZ_HALF_TOL, dz_any=DZ_ANY, stack_two=STACK_TWO,
                stack_one=STACK_ONE, min_half=MIN_HALF, min_half_share=MIN_HALF_SHARE, min_patch=MIN_PATCH,
                patch_xy=PATCH_XY, patch_dz_extra=PATCH_DZ_EXTRA, min_patch_cover=MIN_PATCH_COVER,
                test_loop_types=list(TEST_LOOP_TYPES), split_mode=SPLIT_MODE, domain_sigma=DOMAIN_SIGMA,
                domain_reach=DOMAIN_REACH, raster=RASTER, division_simplify=DIVISION_SIMPLIFY,
                division_min=DIVISION_MIN, end_snap=END_SNAP, partition_jackknife=PARTITION_JACKKNIFE,
                partition_drop=PARTITION_DROP, partition_hold=PARTITION_HOLD, extend_to_rim=EXTEND_TO_RIM,
                evidence_min=EVIDENCE_MIN, sheet_gap=SHEET_GAP)


def c_axis(table):
    """c of the lattice the readings were named in: the half-step's c component is c/2."""
    return 2.0 * abs(float(np.asarray(table.variants['<20-23>_1'])[2]))


def _box(cascade):
    b = np.asarray(cascade.get('box', [0, 0, 0]), float)[:3]
    return b if np.all(b > 0) else None


def _wrap(d, box):
    if box is not None:
        d = d - box * np.round(d / box)
    return d


def _line_ids(ln, local):
    out = []
    for p in ln.get('points') or []:
        li = p[1] if isinstance(p, (list, tuple)) else p
        li = int(li)
        if 0 <= li < len(local):
            out.append(int(local[li]))
    return out


def cluster_readings(cascade, cid, table):
    """Every line of the cluster with a field reading: (index in the cluster's lines, reading name, mean site
    position (minimum image about the first site), global site ids)."""
    lines = ((cascade.get('lines') or {}).get(cid) or {}).get('lines') or []
    local = cascade['clusters'][cid]
    co = cascade['coords']
    box = _box(cascade)
    out = []
    for j, ln in enumerate(lines):
        fa = ln.get('forceAlign')
        if not fa:
            continue
        g = _line_ids(ln, local)
        if not g:
            continue
        P = np.array([co[i][:3] for i in g], float)
        P = P[0] + _wrap(P - P[0], box)
        out.append((j, line_reading(fa, table), P.mean(0), g))
    return out


def column_stack(P, Q, box=None, dz_ok=None):
    """Share of the points P that have a point of Q in the same basal column (|dxy| <= R_COL) whose height
    difference passes dz_ok(|dz|) (default |dz| >= DZ_ANY); minimum image when a box is given."""
    P = np.asarray(P, float).reshape(-1, 3)
    Q = np.asarray(Q, float).reshape(-1, 3)
    if len(P) < 2 or len(Q) < 2:
        return None
    if dz_ok is None:
        def dz_ok(dz):
            return dz >= DZ_ANY
    hit = 0
    for p in P:
        d = _wrap(Q - p, box)
        hit += bool(np.any((np.hypot(d[:, 0], d[:, 1]) <= R_COL) & dz_ok(np.abs(d[:, 2]))))
    return hit / len(P)


def contour_readings(loop, readings):
    want = set(int(i) for i in loop.get('coord_indices') or [])
    return [r for r in readings if want.intersection(r[3])]


def patch_components(members, table, box=None):
    """Connected sets of readings of one half-step class on one plane: [dict(half_step, idx, n, z)], largest
    first. idx indexes members."""
    from scipy.sparse.csgraph import connected_components
    c = c_axis(table)
    out = []
    by = collections.defaultdict(list)
    for i, m in enumerate(members):
        if m[1] and table.is_variant(m[1]):
            by[m[1]].append(i)
    for name, idx in by.items():
        P = np.array([members[i][2] for i in idx], float).reshape(-1, 3)
        d = P[:, None, :] - P[None, :, :]
        if box is not None:
            d -= box * np.round(d / box)
        adj = (np.hypot(d[..., 0], d[..., 1]) <= PATCH_XY) & (np.abs(d[..., 2]) <= c / 2 + PATCH_DZ_EXTRA)
        k, lab = connected_components(adj, directed=False)
        for j in range(k):
            sel = [idx[t] for t in np.where(lab == j)[0]]
            out.append(dict(half_step=name, idx=sel, n=len(sel),
                            z=round(float(np.mean([members[t][2][2] for t in sel])), 2)))
    out.sort(key=lambda x: (-x['n'], x['half_step'], x['z']))
    return out


def atom_budget(loop, table, box=None):
    """Atoms the contour holds against the atoms its reading needs: dict(atoms, two_layers, one_layer), or None
    when the contour carries no c or c+a parent label, no interstitial count or no bounded area."""
    from .hcp_rim import _cut_volume
    label = (loop.get('parent_resultant') or {}).get('label')
    atoms = loop.get('n_sia')
    if label not in table.parents or atoms is None or loop.get('composite'):
        return None
    c = c_axis(table)
    a = float(np.hypot(*np.asarray(table.variants['<20-23>_1'], float)[:2])) * math.sqrt(3.0)
    b = np.zeros(3) if box is None else np.asarray(box, float)
    two = _cut_volume([loop], np.asarray(table.parents[label], float), a, c, b)
    if two is None:
        return None
    one = max(_cut_volume([loop], np.asarray(v, float), a, c, b)['implied_atoms'] for v in table.variants.values())
    return dict(atoms=int(atoms), two_layers=round(two['implied_atoms'], 1), one_layer=round(one, 1))


BUDGET_RULED_OUT = 0.5  # atoms under this share of the two-layer count: not that two-layer loop
BUDGET_APART = 0.25     # the two counts differ by this share of the larger one: the atoms can choose between them


def _too_few_atoms(budget):
    """The contour's atoms rule out its two-layer reading: under half the two-layer count, or, where the two
    counts are well apart, nearer the one-layer count than the two-layer count."""
    if not budget:
        return False
    n, one, two = budget['atoms'], budget['one_layer'], budget['two_layers']
    if n < BUDGET_RULED_OUT * two:
        return True
    return abs(one - two) >= BUDGET_APART * max(one, two) and abs(n - one) < abs(n - two)


def decide(members, readings, table, box=None, loop_type='interstitial', budget=None):
    """The column test for one contour, and the atom budget where the column test does not read one layer.
    members/readings: lists from cluster_readings; budget: atom_budget(loop, table, box) or None."""
    half = [m for m in members if m[1] and table.is_variant(m[1])]
    cls = collections.Counter(m[1] for m in half).most_common()
    rec = dict(n_readings=len(members), n_half=len(half), half_share=round(len(half) / max(len(members), 1), 3),
               classes={n: k for n, k in cls}, rule='c_partner')
    c = c_axis(table)
    P = [m[2] for m in members]
    Q = [r[2] for r in readings]
    st = column_stack(P, Q, box, lambda dz: np.abs(dz - c) <= DZ_C_TOL) if members else None
    sh = column_stack(P, Q, box, lambda dz: np.abs(dz - c / 2) <= DZ_HALF_TOL) if members else None
    sa = column_stack(P, Q, box) if members else None
    rec['stack'] = None if st is None else round(st, 3)
    rec['stack_half'] = None if sh is None else round(sh, 3)
    rec['stack_any'] = None if sa is None else round(sa, 3)
    if len(half) < MIN_HALF or rec['half_share'] < MIN_HALF_SHARE or st is None:
        rec['verdict'] = 'not_half_step_dominated'
    elif str(loop_type) not in TEST_LOOP_TYPES:
        rec['verdict'] = 'not_tested_vacancy'
    elif st > STACK_ONE and not _too_few_atoms(budget):
        rec['verdict'] = 'two_layer' if st >= STACK_TWO else 'unresolved'
    else:
        if st > STACK_ONE:
            rec['rule'] = 'atom_budget'
        comps = patch_components(members, table, box)
        big = [p for p in comps if p['n'] >= MIN_PATCH]
        rec['patch_parts'] = [{k: v for k, v in p.items() if k != 'idx'} for p in big]
        rec['patch_cover'] = round(sum(p['n'] for p in big) / max(len(half), 1), 3)
        rec['patches'] = [p['half_step'] for p in big]
        rec['_components'] = big
        if not big:
            rec['verdict'] = 'one_layer_no_patch'
        elif rec['patch_cover'] < MIN_PATCH_COVER and not _too_few_atoms(budget):
            rec['verdict'] = 'one_layer_fragmented'
        else:
            # patches that hold under half of the readings still name the half-step where the atoms rule out
            # the two-layer reading: the contour cannot keep its c or c+a label
            if rec['patch_cover'] < MIN_PATCH_COVER:
                rec['rule'] = 'atom_budget'
            rec['verdict'] = 'one_layer'
    if budget:
        rec['atom_budget'] = dict(budget)
    return rec


def eligible(loop):
    if loop.get('composite_child') or loop.get('layer_patch'):
        return False
    if loop.get('dissociated'):          # the parent of a dissociated population; its atoms were counted
        return False
    if str(loop.get('burgers_type')) in SKIP_BURGERS:
        return False
    return True


def _cid_key(cid):
    return str(cid)


def _patch_fields(loop, name, table, decision, members, replaced_id, role, part=None):
    pr = dict(label=name, rule='layer_patch', variant_counts={name: len(members)},
              members=len(members), replaced=replaced_id)
    loop['parent_resultant'] = pr
    loop['burgers_type'] = HALF_STEP_BURGERS_TYPE
    loop['burgers_name'] = PATCH_NAME
    loop['orient_full'] = np.array(HALF_STEP_4IDX[name])
    loop['orient'] = int(sum(abs(int(x)) for x in HALF_STEP_4IDX[name]))
    loop['burgers_method'] = 'layer_patch'
    if role == 'relabelled':
        # the old label's vector, magnitude, confidence and line character belong to that label (undo keeps them)
        for k in STALE_BURGERS:
            loop.pop(k, None)
        loop['burgers_magnitude'] = float(np.linalg.norm(np.asarray(table.variants[name], float)))
        loop['burgers_coeff'] = 1.0 / 6.0
    loop['layer_patch'] = dict(role=role, half_step=name, replaced=replaced_id, n_readings=len(members),
                               z=None if part is None else part.get('z'), stack=decision.get('stack'),
                               stack_half=decision.get('stack_half'), version=VERSION)


def _public(dec):
    return {k: v for k, v in dec.items() if not k.startswith('_')}


# ---------------------------------------------------------------------------------------------- 2.2: half-step domains
def _closed_path(points, box):
    """The outline as one continuous closed path (last = first), or None if it does not close in one image."""
    P = np.asarray(points if points is not None else [], float).reshape(-1, 3)
    if len(P) < 3:
        return None
    if not np.allclose(P[0], P[-1]):
        P = np.vstack([P, P[:1]])
    P = np.vstack([P[:1], P[0] + np.cumsum(_wrap(np.diff(P, axis=0), box), axis=0)])
    if np.linalg.norm(P[-1] - P[0]) > 1e-6:       # winds around the periodic box: not one loop
        return None
    return P


def _frame(P):
    """Plane of a closed path: centre, unit normal (pointing up c), in-plane axes e1, e2."""
    Q = P[:-1]
    o = Q.mean(axis=0)
    _, v = np.linalg.eigh(np.cov((Q - o).T))
    n = v[:, 0] if v[2, 0] >= 0 else -v[:, 0]
    e1 = v[:, 2]
    return o, n, e1, np.cross(n, e1)


def _vote(X, P, gid, k):
    """Domain of each point X (n, 2): the class with the largest Gaussian vote of its patch readings P (m, 2),
    -1 where no patch reading lies within DOMAIN_REACH. Ties go to the class listed first."""
    lab = np.full(len(X), -1, int)
    if not len(P) or not len(X):
        return lab
    one = np.zeros((len(P), k))
    one[np.arange(len(P)), gid] = 1.0
    for s in range(0, len(X), 2048):
        d2 = ((X[s:s + 2048, None, :] - P[None, :, :]) ** 2).sum(-1)
        rho = np.exp(-d2 / (2.0 * DOMAIN_SIGMA ** 2)) @ one
        lab[s:s + 2048] = np.where(d2.min(axis=1) <= DOMAIN_REACH ** 2, np.argmax(rho, axis=1), -1)
    return lab


def _inside(poly, X):
    """Even-odd test of the points X (n, 2) against the closed polygon poly (m, 2)."""
    x, y = X[:, 0], X[:, 1]
    out = np.zeros(len(X), bool)
    P = poly[:-1]
    for (x1, y1), (x2, y2) in zip(P, np.roll(P, -1, axis=0)):
        if y1 == y2:
            continue
        out ^= ((y1 > y) != (y2 > y)) & (x < x1 + (y - y1) * (x2 - x1) / (y2 - y1))
    return out


def _raster(O2):
    """Cell centres inside the outline: (centres (n, 2), shape (ny, nx), flat indices of the inside, origin, step)."""
    lo, hi = O2.min(axis=0), O2.max(axis=0)
    step = max(RASTER, float(np.sqrt(np.prod(np.maximum(hi - lo, RASTER)) / RASTER_MAX_CELLS)))
    nx, ny = (int(np.ceil(x)) + 1 for x in (hi - lo) / step)
    gx, gy = np.meshgrid(lo[0] + (np.arange(nx) + 0.5) * step, lo[1] + (np.arange(ny) + 0.5) * step)
    G = np.c_[gx.ravel(), gy.ravel()]
    idx = np.nonzero(_inside(O2, G))[0]
    return G[idx], (ny, nx), idx, lo, step


def _label_image(shape, idx, lab):
    img = np.full(shape[0] * shape[1], -2, int)      # -2 outside, -1 inside without a domain
    img[idx] = lab
    return img.reshape(shape)


def _region(img, k):
    """Union of the raster cells of domain k, in cell units (exact shared edges between neighbouring domains)."""
    from shapely.geometry import box as cell
    from shapely.ops import unary_union
    cells = []
    for y in range(img.shape[0]):
        d = np.diff(np.r_[0, (img[y] == k).astype(np.int8), 0])
        cells += [cell(a, y, b, y + 1) for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0])]
    return unary_union(cells) if cells else None


def _divisions(img, lo, step, k, O2):
    """Shared boundaries of every two domains: [(i, j, xy (n, 2), length)], simplified, ends near the rim put on it."""
    from shapely.geometry import LineString, MultiLineString, Point
    from shapely.ops import linemerge
    rim = LineString(O2)
    reg = [_region(img, i) for i in range(k)]
    out = []
    for i in range(k):
        for j in range(i + 1, k):
            if reg[i] is None or reg[j] is None:
                continue
            shared = reg[i].boundary.intersection(reg[j].boundary)
            parts = []
            for g in getattr(shared, 'geoms', [shared]):
                if g.geom_type == 'LineString':
                    parts.append(g)
                elif g.geom_type == 'MultiLineString':
                    parts.extend(g.geoms)
            parts = [g for g in parts if not g.is_empty and g.length > 0]      # an intersection can hold empty pieces
            if not parts:
                continue
            merged = linemerge(MultiLineString(parts)).simplify(DIVISION_SIMPLIFY / step)
            for g in getattr(merged, 'geoms', [merged]):
                if g.geom_type != 'LineString':
                    continue
                xy = np.asarray(g.coords, float) * step + lo
                for e in (0, -1):
                    if rim.distance(Point(xy[e])) <= END_SNAP:
                        q = rim.interpolate(rim.project(Point(xy[e])))
                        xy[e] = (q.x, q.y)
                L = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
                if L >= DIVISION_MIN:
                    out.append((i, j, xy, L))
    return out


def _holds(xy, i, j, img, lo, step):
    """Share of the points along a division (one per raster step) that have both its domains within PARTITION_HOLD
    in another labelling of the same raster."""
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    t = np.linspace(0.0, s[-1], max(2, int(s[-1] / step) + 1))
    P = np.c_[np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])]
    r = int(np.ceil(PARTITION_HOLD / step))
    ny, nx = img.shape
    hit = 0
    for x, y in ((P - lo) / step).astype(int):
        w = img[max(0, y - r):min(ny, y + r + 1), max(0, x - r):min(nx, x + r + 1)]
        hit += bool((w == i).any() and (w == j).any())
    return hit / len(P)


def _complete(img):
    """The read labelling with its gaps filled: every inside cell without a domain (-1) takes the domain of the
    nearest cell that has one, the distance measured inside the outline (moves of 1 and sqrt 2 cells between
    neighbouring inside cells), so a domain never reaches across a notch of the outline. The divisions of the
    filled image run on through the unread area to the rim. A cell that no domain reaches stays -1."""
    import heapq
    ny, nx = img.shape
    lab = img.ravel().tolist()
    if -1 not in lab or max(lab) < 0:
        return img.copy()
    free = (img.ravel() == -1).tolist()
    moves = [(dy, dx, math.hypot(dy, dx)) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    pad = np.pad(img, 1, constant_values=-2)
    near = np.zeros(img.shape, bool)
    for dy, dx, _ in moves:
        near |= pad[1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx] == -1
    dist = [0.0 if v >= 0 else math.inf for v in lab]
    heap = [(0.0, int(q)) for q in np.flatnonzero((img >= 0) & near)]
    heapq.heapify(heap)
    while heap:
        d, q = heapq.heappop(heap)
        if d > dist[q]:
            continue
        y, x = divmod(q, nx)
        for dy, dx, w in moves:
            yy, xx = y + dy, x + dx
            if 0 <= yy < ny and 0 <= xx < nx:
                r = yy * nx + xx
                if free[r] and d + w < dist[r]:
                    dist[r] = d + w
                    lab[r] = lab[q]
                    heapq.heappush(heap, (d + w, r))
    return np.asarray(lab, int).reshape(img.shape)


def _nearest_label(X, img, lo, step, reach=6):
    """Domain of the labelled raster cell nearest each point X (n, 2), searched within `reach` cells; -1 if none."""
    ny, nx = img.shape
    out = np.full(len(X), -1, int)
    F = (np.asarray(X, float).reshape(-1, 2) - lo) / step - 0.5          # fractional cell index (x, y)
    for q, (fx, fy) in enumerate(F):
        cx, cy = int(round(fx)), int(round(fy))
        for r in range(reach + 1):
            y0, y1, x0, x1 = max(0, cy - r), min(ny, cy + r + 1), max(0, cx - r), min(nx, cx + r + 1)
            if y0 >= y1 or x0 >= x1:
                continue
            w = img[y0:y1, x0:x1]
            ok = np.argwhere(w >= 0)
            if len(ok):
                b = ok[int(np.argmin((ok[:, 0] + y0 - fy) ** 2 + (ok[:, 1] + x0 - fx) ** 2))]
                out[q] = int(w[b[0], b[1]])
                break
    return out


def _evidence(xy, i, j, img, lo, step):
    """Arc-length runs [(s0, s1, read)] along a division: read where both its domains lie within PARTITION_HOLD in
    the read labelling img. A run shorter than EVIDENCE_MIN joins its longer neighbour."""
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    n = max(2, int(s[-1] / step) + 1)
    t = np.linspace(0.0, s[-1], n)
    P = np.c_[np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])]
    r = int(np.ceil(PARTITION_HOLD / step))
    ny, nx = img.shape
    runs = []
    for q, (x, y) in enumerate(((P - lo) / step).astype(int)):
        w = img[max(0, y - r):min(ny, y + r + 1), max(0, x - r):min(nx, x + r + 1)]
        f = bool((w == i).any() and (w == j).any())
        if runs and runs[-1][2] == f:
            runs[-1][1] = q
        else:
            runs.append([q, q, f])

    def extent(u):
        a = 0.0 if u[0] == 0 else 0.5 * (t[u[0] - 1] + t[u[0]])
        b = s[-1] if u[1] == n - 1 else 0.5 * (t[u[1]] + t[u[1] + 1])
        return float(a), float(b)

    while len(runs) > 1:
        L = [extent(u)[1] - extent(u)[0] for u in runs]
        q = int(np.argmin(L))
        if L[q] >= EVIDENCE_MIN:
            break
        m = max([x for x in (q - 1, q + 1) if 0 <= x < len(runs)], key=lambda x: L[x])
        a, b = min(q, m), max(q, m)
        runs[a:b + 1] = [[runs[a][0], runs[b][1], runs[m][2]]]
        merged = []
        for u in runs:
            if merged and merged[-1][2] == u[2]:
                merged[-1][1] = u[1]
            else:
                merged.append(u)
        runs = merged
    return [(*extent(u), u[2]) for u in runs]


def _piece(xy, a, b):
    """The part of the polyline xy between arc lengths a and b."""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]

    def at(v):
        return [float(np.interp(v, s, xy[:, 0])), float(np.interp(v, s, xy[:, 1]))]
    return np.asarray([at(a)] + [xy[q].tolist() for q in range(len(s)) if a < s[q] < b] + [at(b)], float)


def _runs(key):
    """Cyclic runs of equal keys along the closed rim: (cuts, runs of arc indices)."""
    nA = len(key)
    cuts = [t for t in range(nA) if key[t] != key[t - 1]]
    if not cuts:
        return cuts, [list(range(nA))]
    return cuts, [[(cuts[q] + s) % nA for s in range((cuts[(q + 1) % len(cuts)] - cuts[q]) % nA or nA)]
                  for q in range(len(cuts))]


def _smooth_rim(key, arc):
    """Rim arcs as (domain, read): a stretch shorter than EVIDENCE_MIN between stretches of its own domain takes
    their evidence, so the evidence does not flicker where the rim runs along the edge of reach."""
    key = list(key)
    for _ in range(len(key)):
        cuts, runs = _runs(key)
        if len(runs) < 2:
            break
        for q, run in enumerate(runs):
            g, ok = key[run[0]]
            kp, kn = key[runs[q - 1][0]], key[runs[(q + 1) % len(runs)][0]]
            if g >= 0 and kp[0] == g and kn[0] == g and float(arc[run].sum()) < EVIDENCE_MIN:
                for t in run:
                    key[t] = (g, kp[1])
                break
        else:
            break
    return key


def _mb_name(v4, denom):
    """'1/3[01-10]' for a four-index vector in units of 1/denom, reduced."""
    v = [int(x) for x in v4]
    g = denom
    for x in v:
        g = math.gcd(g, abs(x))
    v, d = [x // g for x in v], denom // g
    s = ''.join(str(x) for x in v)
    return f'1/{d}[{s}]' if d > 1 else f'[{s}]'


def _azimuth(table, name):
    v = np.asarray(table.variants[name], float)
    return int(round(math.degrees(math.atan2(v[1], v[0])))) % 360


def _step_family(table, hi, hj):
    """Family of h_i - h_j: 'p' (60 deg apart), 'a' (120 deg), 'unresolved' (180 deg: two p steps)."""
    d = abs(_azimuth(table, hi) - _azimuth(table, hj)) % 360
    return {60: 'p', 120: 'a'}.get(min(d, 360 - d), 'unresolved')


def sheets(comps, c, box=None):
    """The patches grouped into one-layer sheets by height: sorted by z, a gap above SHEET_GAP * c starts a new
    sheet. Periodic heights are taken as they come (a contour is unwrapped before its readings are made)."""
    if not comps:
        return []
    order = sorted(comps, key=lambda p: p['z'])
    out = [[order[0]]]
    for p in order[1:]:
        if p['z'] - out[-1][-1]['z'] > SHEET_GAP * c:
            out.append([p])
        else:
            out[-1].append(p)
    return out


def _whole_partials(loop):
    """HD-003 option A, HD-005: a contour that is a partial of an accepted parent (``partial_of`` with ``whole``,
    set by interface._dissociated_parent in the sub-modes of perfect mode) is one partial loop per sheet, carrying
    the half-step most of its readings name, with no internal divisions, as the partial loops of a dissociated loop
    in the cubic close-packed analysis."""
    return bool((loop.get('partial_of') or {}).get('whole'))


def _dominant(parts):
    """The half-step held by most readings of the parts, and the counts it was chosen from."""
    counts = collections.Counter()
    for p in parts:
        counts[p['half_step']] += p['n']
    return max(sorted(counts), key=lambda h: counts[h]), dict(counts)


HALFWAY_AXIAL_DEG = 15.0    # a reading within this of c has no in-plane azimuth (a c or c/2 bond); it is not asked
HALFWAY_P_BAND = 15.0       # deg: azimuth within this of a half-step (30 + 60k) reads p-type, else a-type (60k)


def sheet_members(members, comps, table, box=None):
    """Every reading of the contour (whatever direction it was matched to) assigned to the nearest sheet of its
    half-step patches, within c/2 + PATCH_DZ_EXTRA along c. Returns [[member index]] per sheet of sheets()."""
    c = c_axis(table)
    groups = sheets(comps, c, box) or [comps]
    zs = [float(np.average([p['z'] for p in g], weights=[p['n'] for p in g])) for g in groups]
    out = [[] for _ in groups]
    for i, m in enumerate(members):
        dz = [abs(_wrap(np.array([0., 0., float(m[2][2]) - z]), box)[2]) if box is not None else abs(float(m[2][2]) - z)
              for z in zs]
        k = int(np.argmin(dz))
        if dz[k] <= c / 2 + PATCH_DZ_EXTRA:
            out[k].append(i)
    return groups, out


def halfway_reading(members, lines, table):
    """In-plane azimuth of the raw direction of each reading (the line's own fit eq.t, signed along c), against the
    half-step azimuths 30 + 60k (c/2+p) and the a azimuths 60k ((c+a)/2 = c/2 + a/2, half-way between two
    neighbouring half-steps). HD-003 option B; a measure, it changes nothing."""
    cdir = np.asarray(table.parents['<c>'], float)
    cdir = cdir / np.linalg.norm(cdir)
    x = np.asarray(table.parents['<c+a>_0'], float)
    x = x - (x @ cdir) * cdir
    x = x / np.linalg.norm(x)
    y = np.cross(cdir, x)
    off, axial = [], 0
    for m in members:
        ln = lines[m[0]] if m[0] < len(lines) else {}
        eq = ln.get('eq')                   # the line's own fit; forceAlign['eq'] is the snapped direction
        if eq is None:
            continue
        t = np.asarray(eq.t, float)
        t = t if t @ cdir >= 0 else -t
        polar = np.degrees(np.arccos(np.clip(t @ cdir / np.linalg.norm(t), -1, 1)))
        if polar < HALFWAY_AXIAL_DEG:
            axial += 1
            continue
        phi = np.degrees(np.arctan2(t @ y, t @ x)) % 60.0
        off.append(abs(phi - 30.0))          # 0: on a half-step azimuth, 30: on an a azimuth (half-way)
    off = np.asarray(off, float)
    n = len(off)
    return dict(n=int(n), axial=int(axial), share_a=float(np.mean(off > HALFWAY_P_BAND)) if n else None,
                median_off_deg=float(np.median(off)) if n else None)


def _sheet_contours(cid, loop, members, groups, lines, build_patch, table, box, dec, lid):
    """One contour per sheet: built from the sheet's lines at its height, then divided among its half-step domains
    or relabelled to its one half-step. Returns [(loop, record)] or None when a sheet cannot be drawn."""
    whole = _whole_partials(loop)
    out = []
    for g in groups:
        idx = sorted({i for p in g for i in p['idx']})
        at = {i: k for k, i in enumerate(idx)}
        own = [members[i] for i in idx]
        parts = [dict(p, idx=[at[i] for i in p['idx']]) for p in sorted(g, key=lambda p: (-p['n'], p['half_step']))]
        lp = build_patch(cid, [lines[m[0]] for m in own], parts[0]['half_step'], loop.get('loop_type', 'interstitial'))
        if lp is None:
            return None
        rec = None
        if whole:
            name, counts = _dominant(parts)
            parts = [dict(p, half_step=name) for p in parts]
            lp['partial_of'] = copy.deepcopy(loop['partial_of'])
            lp['whole_partial'] = dict(half_steps=counts, rule='HD-003 option A')
        elif len({p['half_step'] for p in parts}) >= 2:
            rec = partition_outline(lp, own, parts, table, box)
            if rec is not None and rec['n_domains'] < 2:
                found = [d['half_step'] for d in rec['domains'] if d['area'] > 0 or d['rim_length'] > 0]
                parts = [p for p in parts if p['half_step'] == found[0]] if found else parts[:1]
                rec = None
        z = round(float(np.average([p['z'] for p in g], weights=[p['n'] for p in g])), 2)
        out.append((lp, rec, own, parts, z))
    return out


def partition_outline(loop, members, comps, table, box=None, seed=0):
    """Divide a one-layer contour's own outline among the half-step classes of its patches (comps from decide;
    members from contour_readings). Returns the composite record (segments: rim pieces and divisions, domains,
    partition parameters; no id, no children), or None when the outline is not one closed loop."""
    O = _closed_path(loop.get('points'), box)
    if O is None:
        return None
    o, n, e1, e2 = _frame(O)

    def to2(X):
        return np.c_[(X - o) @ e1, (X - o) @ e2]

    O2 = to2(O)
    names = sorted({p['half_step'] for p in comps})
    k = len(names)
    rows = [(i, names.index(p['half_step'])) for p in comps for i in p['idx']]
    R3 = np.array([members[i][2] for i, _ in rows], float).reshape(-1, 3)
    R3 = o + _wrap(R3 - o, box)
    P, gid = to2(R3), np.array([g for _, g in rows], int)
    arc = np.linalg.norm(np.diff(O, axis=0), axis=1)
    mid = 0.5 * (O2[:-1] + O2[1:])
    rim_read = _vote(mid, P, gid, k)
    G, shape, idx, lo, step = _raster(O2)
    img_read = _label_image(shape, idx, _vote(G, P, gid, k))
    extend = bool(EXTEND_TO_RIM)
    img = _complete(img_read) if extend else img_read
    rim = rim_read.copy()
    if extend and (rim < 0).any():
        rim[rim < 0] = _nearest_label(mid[rim < 0], img, lo, step)
    pieces = []                                     # (i, j, xy, length, read)
    for i, j, xy, L in _divisions(img, lo, step, k, O2):
        for a, b, ok in (_evidence(xy, i, j, img_read, lo, step) if extend else [(0.0, L, True)]):
            whole = a <= 1e-9 and b >= L - 1e-9
            pieces.append((i, j, xy if whole else _piece(xy, a, b), L if whole else b - a, ok))
    # robustness of the read pieces: the same partition with PARTITION_DROP of the patch readings dropped
    rng = np.random.default_rng(seed)
    rim_kept, div_kept = [], [[] for _ in pieces]
    for _ in range(int(PARTITION_JACKKNIFE)):
        m = rng.random(len(P)) >= PARTITION_DROP
        rim_kept.append(_vote(mid, P[m], gid[m], k) == rim_read)
        alt = _label_image(shape, idx, _vote(G, P[m], gid[m], k))
        for q, (i, j, xy, _, ok) in enumerate(pieces):
            if ok:
                div_kept[q].append(_holds(xy, i, j, alt, lo, step))
    Pl = np.asarray(loop.get('points'), float).reshape(-1, 3)
    in_box = box is not None and bool(np.all((Pl >= 0) & (Pl < box)))

    def place(X):                                   # the periodic image the contour's own points use
        X = np.asarray(X, float)
        return (X % box) if in_box else X

    az = {nm: _azimuth(table, nm) for nm in names}
    segs = []
    key = list(zip(rim.tolist(), (rim_read >= 0).tolist()))      # (domain, read) of every rim arc
    if extend:
        key = _smooth_rim(key, arc)
    cuts, runs = _runs(key)
    labels = [key[r[0]][0] for r in runs]
    for q, run in enumerate(runs):
        g, ok = key[run[0]]
        L = float(arc[run].sum())
        pts = np.vstack([O[run[0]]] + [O[t + 1] for t in run])
        rob = float(np.mean([arc[run][h[run]].sum() / L for h in rim_kept])) if (ok and rim_kept and L > 0) else None
        base = dict(role='rim', length=L, closed=not cuts, n_arcs=len(run), robust_class=rob, points=place(pts).tolist())
        side = [labels[q - 1], labels[(q + 1) % len(runs)]] if cuts else []
        how = 'read'
        if g < 0:
            if not (side and side[0] == side[1] and side[0] >= 0):
                segs.append(dict(base, cls='unresolved', name=f'no half-step patch within {DOMAIN_REACH:g} A of the rim',
                                 between=[names[x] if x >= 0 else None for x in side]))
                continue
            # between two runs of one half-step: no division reaches the rim here, so no node, so the same vector
            g, how = side[0], 'carried'
        elif not ok:
            how = 'carried' if (side and side[0] == side[1] == g) else 'extended'
        nm = names[g]
        h = np.asarray(table.variants[nm], float)
        mb = _mb_name(HALF_STEP_4IDX[nm], 6)
        rec = dict(base, cls='half', name=f'Frank {mb}', half_step=nm, b_standard=np.round(h, 4).tolist(),
                   b_standard_mb=mb, variant_shares={nm: 1.0})
        if how == 'carried':
            rec.update(name=f'Frank {mb}, carried along the rim', carried=True, robust_class=None,
                       basis=f'no half-step patch within {DOMAIN_REACH:g} A; the rim on both sides carries {nm} and no '
                             'division meets it here, so no node changes the vector')
        elif how == 'extended':
            rec.update(name=f'Frank {mb}, extended to the rim', extended=True, robust_class=None,
                       basis=f'no half-step patch within {DOMAIN_REACH:g} A; the nearest domain inside the outline is '
                             f'c/2+p at {az[nm]} deg, and the divisions run on to the rim, so the node lies where one '
                             'meets it')
        segs.append(rec)
    for (i, j, xy, L, ok), kept in zip(pieces, div_kept):
        hi, hj = names[i], names[j]
        fam = _step_family(table, hi, hj)
        mb = _mb_name(np.subtract(HALF_STEP_4IDX[hi], HALF_STEP_4IDX[hj]), 6)
        what = {'p': f'p {mb}', 'a': f'<a> {mb}', 'unresolved': f'two p steps {mb}, no single line'}[fam]
        X = o + np.outer(xy[:, 0], e1) + np.outer(xy[:, 1], e2)
        dv = np.asarray(table.variants[hi], float) - np.asarray(table.variants[hj], float)
        rec = dict(role='division', cls=fam, name=f'{what}: division between c/2+p at {az[hi]} deg and c/2+p '
                   f'at {az[hj]} deg', halves=[hi, hj], b_standard=None if fam == 'unresolved' else
                   np.round(dv, 4).tolist(), b_standard_mb=None if fam == 'unresolved' else mb, length=L,
                   closed=False, robust_class=float(np.mean(kept)) if kept else None, points=place(X).tolist())
        if not ok:
            rec.update(name=rec['name'] + ', extended through unread area', extended=True, robust_class=None,
                       basis=f'no half-step patch within {DOMAIN_REACH:g} A on one side or both; the division runs on '
                             'between the two nearest domains, measured inside the outline, to the rim')
        segs.append(rec)
    domains = []
    for g, nm in enumerate(names):
        own = [p for p in comps if p['half_step'] == nm]
        domains.append(dict(half_step=nm, name=f'c/2+p at {az[nm]} deg', b_standard_mb=_mb_name(HALF_STEP_4IDX[nm], 6),
                            n_readings=int(sum(p['n'] for p in own)), n_patches=len(own),
                            z=sorted(float(p['z']) for p in own),
                            area=round(float((img_read == g).sum()) * step * step, 2),
                            area_extended=round(float(((img == g) & (img_read != g)).sum()) * step * step, 2),
                            rim_length=round(float(arc[rim == g].sum()), 3),
                            rim_read=round(float(arc[rim_read == g].sum()), 3)))
    found = [d for d in domains if d['area'] > 0 or d['rim_length'] > 0]
    div_len, div_ext = collections.Counter(), collections.Counter()
    for s in segs:
        if s['role'] == 'division':
            div_len[s['cls']] += s['length']
            if s.get('extended'):
                div_ext[s['cls']] += s['length']
    unres = [s for s in segs if s['role'] == 'rim' and s['cls'] == 'unresolved']
    carried = [s for s in segs if s.get('carried')]
    rim_ext = [s for s in segs if s['role'] == 'rim' and s.get('extended')]
    return dict(label=COMPOSITE_LABEL, name=DOMAINS_NAME, statement=DOMAINS_STATEMENT, source='layer_patch_domains',
                version=VERSION, drawn_on='own plane',
                plane=dict(normal=np.round(n, 5).tolist(), origin=np.round(place(o), 4).tolist(),
                           from_c_deg=float(np.degrees(np.arccos(min(1.0, abs(float(n[2])))))),
                           half_thickness=float(np.max(np.abs((R3 - o) @ n))) if len(R3) else 0.0,
                           points='the contour outline as drawn; patch readings projected orthogonally on its plane'),
                footprint=dict(outline=place(O).tolist(), outline_length=float(arc.sum()),
                               outline_area=float(abs(np.dot(O2[:-1, 0], O2[1:, 1]) - np.dot(O2[1:, 0], O2[:-1, 1])) / 2),
                               n_pieces=1),
                domains=domains, n_domains=len(found), segments=segs, n_segments=len(segs), rim_length=float(arc.sum()),
                division_length={f: round(v, 3) for f, v in sorted(div_len.items())},
                unresolved_rim=dict(length=round(sum(s['length'] for s in unres), 3),
                                    carried=round(sum(s['length'] for s in carried), 3),
                                    extended=round(sum(s['length'] for s in rim_ext), 3)),
                extended=dict(rim=round(sum(s['length'] for s in rim_ext), 3),
                              division={f: round(v, 3) for f, v in sorted(div_ext.items())}),
                partition=dict(sigma=DOMAIN_SIGMA, reach=DOMAIN_REACH, raster=step, simplify=DIVISION_SIMPLIFY,
                               division_min=DIVISION_MIN, end_snap=END_SNAP, jackknife=int(PARTITION_JACKKNIFE),
                               drop=PARTITION_DROP, hold=PARTITION_HOLD, seed=seed, extend_to_rim=extend,
                               evidence_min=EVIDENCE_MIN),
                children=[])


def _domain_fields(loop, rec, decision, members, comps, replaced_id, old):
    """Install a half-step domain composite on its contour (the outline and length stay)."""
    for k in STALE_BURGERS:
        loop.pop(k, None)
    counts = collections.Counter()
    for p in comps:
        counts[p['half_step']] += p['n']
    loop['composite'] = rec
    loop['burgers_type'] = COMPOSITE_LABEL
    loop['burgers_name'] = DOMAINS_NAME
    loop['burgers_method'] = 'layer_patch_domains'
    loop['parent_resultant'] = dict(label=COMPOSITE_LABEL, rule='layer_patch_domains', variant_counts=dict(counts),
                                    members=int(sum(counts.values())), replaced=replaced_id)
    loop['layer_patch'] = dict(role='domains', half_steps=[d['half_step'] for d in rec['domains']],
                               replaced=replaced_id, n_readings=int(sum(counts.values())),
                               stack=decision.get('stack'), stack_half=decision.get('stack_half'), version=VERSION)
    if old is not None:
        loop['layer_patch']['replaced_composite'] = old


def _kept(loop):
    """The fields a relabel or a domain composite replaces, for an exact undo."""
    return dict(fields={k: copy.deepcopy(loop[k]) for k in KEPT_FIELDS if k in loop},
                absent=[k for k in KEPT_FIELDS if k not in loop])


def _relabel(loop, name, own, z, table, dec, lid, cid, summary):
    summary['relabelled'][lid] = dict(cluster_key=cid, **_kept(loop))
    comp = loop.pop('composite', None)
    _patch_fields(loop, name, table, dec, own, lid, 'relabelled', dict(z=z))
    if comp is not None:            # a one-layer loop of one half-step is not a composite; its record stays here
        loop['layer_patch']['replaced_composite'] = comp
    dec['action'] = 'relabelled'


def apply_layer_patches(cascade, build_patch, table):
    """Run the column test on every eligible contour of an HCP cascade and relabel one-layer contours or divide
    them among their half-step domains (SPLIT_MODE 'domains'; 'patches': split them into patch contours).

    build_patch(cid, lines, name, loop_type) -> loop dict or None: the caller's contour for one patch (lines:
    the patch's line dicts), drawn on the basal plane at the patch's height; used only by SPLIT_MODE 'patches'.
    Returns the decision summary stored in cascade['hcp_layer_patches']."""
    from .interface import composite_id
    box = _box(cascade)
    summary = dict(version=VERSION, params=params(), decisions=[], replaced={}, relabelled={}, domains={})
    loops = cascade.get('loops') or {}
    for cid in list(loops.keys()):
        group = loops[cid]
        if not group:
            continue
        readings = cluster_readings(cascade, cid, table)
        if not readings:
            continue
        lines = ((cascade.get('lines') or {}).get(cid) or {}).get('lines') or []
        for loop in list(group):
            if not eligible(loop):
                continue
            members = contour_readings(loop, readings)
            if not members:
                continue
            dec = decide(members, readings, table, box, loop.get('loop_type', 'interstitial'),
                         atom_budget(loop, table, box))
            lid = composite_id(cid, loop)
            pr = loop.get('parent_resultant') or {}
            dec.update(contour=lid, cluster=_cid_key(cid), loop_index=loop.get('loop_index'),
                       loop_type=loop.get('loop_type'), burgers_type=loop.get('burgers_type'), label=pr.get('label'),
                       length=float(loop.get('length') or 0.0))
            loop['layer_patches'] = {k: v for k, v in _public(dec).items() if k not in ('contour',)}
            comps = dec.pop('_components', None)
            if dec['verdict'] != 'one_layer':
                summary['decisions'].append(dec)
                continue
            groups = sheets(comps, c_axis(table)) if SPLIT_MODE == 'domains' else []
            if len(groups) >= 2:
                try:
                    built = _sheet_contours(cid, loop, members, groups, lines, build_patch, table, box, dec, lid)
                except Exception as exc:        # a sheet that cannot be drawn keeps the one-plane reading below
                    dec['sheet_error'] = repr(exc)[:300]
                    built = None
                if built:
                    pos = next(i for i, l in enumerate(group) if l is loop)
                    nxt = 1 + max(int(l.get('loop_index') or 0) for l in group)
                    new = []
                    for i, (lp, rec, own, parts, z) in enumerate(built):
                        lp['loop_index'] = nxt + i
                        lp['loop_type'] = loop.get('loop_type')
                        if rec is not None:
                            nid = composite_id(cid, lp)
                            rec['id'] = nid
                            _domain_fields(lp, rec, dec, own, parts, lid, None)
                            lp['layer_patch'].update(sheet=dict(z=z, of=len(built)))
                        else:
                            _patch_fields(lp, parts[0]['half_step'], table, dec, own, lid, 'patch', dict(z=z))
                            lp['layer_patch']['sheet'] = dict(z=z, of=len(built))
                        new.append(lp)
                    summary['replaced'][lid] = dict(cluster_key=cid, position=pos, loop=loop,
                                                    patches=[composite_id(cid, lp) for lp in new])
                    group[pos:pos + 1] = new
                    for other in group:
                        ch = other.get('composite_child')
                        if not ch or ch.get('parent_composite') != lid:
                            continue
                        xyz = np.asarray(ch.get('centroid') or [0, 0, 0], float)

                        def dist(lp):
                            P = np.asarray(lp.get('points'), float).reshape(-1, 3)
                            return float(np.min(np.linalg.norm(_wrap(P - xyz, box), axis=1))) if len(P) else np.inf
                        tgt = min(new, key=dist)
                        ch['layer_patch_from'] = dict(parent_composite=ch['parent_composite'],
                                                      parent_loop_index=ch.get('parent_loop_index'))
                        ch['parent_composite'] = composite_id(cid, tgt)
                        ch['parent_loop_index'] = tgt.get('loop_index')
                    dec.update(action='sheets', sheet_z=[b[4] for b in built], patch_ids=summary['replaced'][lid]['patches'],
                               patch_lengths=[round(float(lp.get('length') or 0.0), 2) for lp in new])
                    summary['decisions'].append(dec)
                    continue
                if built is None and 'sheet_error' not in dec:
                    dec['sheet_error'] = 'a sheet contour could not be built'
            if SPLIT_MODE == 'domains' and _whole_partials(loop):
                name, counts = _dominant(comps)
                z = round(float(np.average([p['z'] for p in comps], weights=[p['n'] for p in comps])), 2)
                _relabel(loop, name, members, z, table, dec, lid, cid, summary)
                loop['whole_partial'] = dict(half_steps=counts, rule='HD-003 option A, HD-005')
                dec['n_patches'] = len(comps)
                summary['decisions'].append(dec)
                continue
            if SPLIT_MODE == 'domains':
                classes = sorted({p['half_step'] for p in comps})
                rec = None
                if len(classes) >= 2:
                    try:
                        rec = partition_outline(loop, members, comps, table, box)
                    except Exception as exc:    # a partition that cannot be drawn keeps the contour as it was
                        dec['partition_error'] = repr(exc)[:300]
                    if rec is None:
                        dec['action'] = 'partition_failed'
                        summary['decisions'].append(dec)
                        continue
                if rec is not None and rec['n_domains'] >= 2:
                    summary['domains'][lid] = dict(cluster_key=cid, **_kept(loop))
                    old = loop.pop('composite', None)
                    rec['id'] = lid
                    rec['children'] = list((old or {}).get('children') or [])
                    _domain_fields(loop, rec, dec, members, comps, lid, old)
                    dec.update(action='domains', domains={d['half_step']: d['rim_length'] for d in rec['domains']},
                               division_length=rec['division_length'], unresolved_rim=rec['unresolved_rim'],
                               n_segments=rec['n_segments'])
                    summary['decisions'].append(dec)
                    continue
                # one half-step class, or one domain on the outline: the whole contour carries that half-step
                found = classes if rec is None else [d['half_step'] for d in rec['domains']
                                                     if d['area'] > 0 or d['rim_length'] > 0]
                if not found:
                    dec['action'] = 'partition_failed'
                    summary['decisions'].append(dec)
                    continue
                name = found[0]
                parts = [p for p in comps if p['half_step'] == name]
                own = [members[i] for p in parts for i in p['idx']]
                z = round(float(np.average([p['z'] for p in parts], weights=[p['n'] for p in parts])), 2)
                _relabel(loop, name, own, z, table, dec, lid, cid, summary)
                dec['n_patches'] = len(parts)
                summary['decisions'].append(dec)
                continue
            if len(comps) == 1:
                part = comps[0]
                _relabel(loop, part['half_step'], [members[i] for i in part['idx']], part['z'], table, dec, lid, cid,
                         summary)
                summary['decisions'].append(dec)
                continue
            built = []
            for part in comps:
                name = part['half_step']
                own = [members[i] for i in part['idx']]
                pl = [lines[m[0]] for m in own]
                try:
                    lp = build_patch(cid, pl, name, loop.get('loop_type', 'interstitial'))
                except Exception as exc:        # a patch that cannot be drawn keeps the contour as it was
                    dec['build_error'] = repr(exc)[:300]
                    lp = None
                if lp is None:
                    built = None
                    break
                built.append((name, own, lp, part))
            if not built:
                dec['action'] = 'patch_build_failed'
                summary['decisions'].append(dec)
                continue
            pos = next(i for i, l in enumerate(group) if l is loop)
            nxt = 1 + max(int(l.get('loop_index') or 0) for l in group)
            new = []
            for i, (name, own, lp, part) in enumerate(built):
                lp['loop_index'] = nxt + i
                lp['loop_type'] = loop.get('loop_type')
                _patch_fields(lp, name, table, dec, own, lid, 'patch', part)
                new.append(lp)
            summary['replaced'][lid] = dict(cluster_key=cid, position=pos, loop=loop,
                                            patches=[composite_id(cid, lp) for lp in new])
            group[pos:pos + 1] = new
            # children of a replaced composite: kept as children, re-pointed to the nearest patch
            for other in group:
                ch = other.get('composite_child')
                if not ch or ch.get('parent_composite') != lid:
                    continue
                xyz = np.asarray(ch.get('centroid') or [0, 0, 0], float)

                def dist(lp):
                    P = np.asarray(lp.get('points'), float).reshape(-1, 3)
                    return float(np.min(np.linalg.norm(_wrap(P - xyz, box), axis=1))) if len(P) else np.inf
                tgt = min(new, key=dist)
                ch['layer_patch_from'] = dict(parent_composite=ch['parent_composite'], parent_loop_index=ch.get('parent_loop_index'))
                ch['parent_composite'] = composite_id(cid, tgt)
                ch['parent_loop_index'] = tgt.get('loop_index')
            dec['action'] = 'split'
            dec['patch_ids'] = summary['replaced'][lid]['patches']
            dec['patch_lengths'] = [round(float(lp.get('length') or 0.0), 2) for lp in new]
            summary['decisions'].append(dec)
    attach_tube_walls(cascade, summary, box)
    cascade['hcp_layer_patches'] = summary
    return summary


WALL_REACH_A = 6.5          # A, about 2a: a piece attached to a partial loop comes this close to it


def attach_tube_walls(cascade, summary, box=None):
    """HD-003, PRINCIPLES P7 (every rule of hcp_rim.parent_rule but 'v25'): the pieces of a dissociated loop that
    are not one of its one-layer partial loops (the wall of the fault tube between two sheets, 3 nm c+a at the
    minima: 10 and 11 interstitials beside sheets of 35 and 28) are attached to the nearest partial loop as child
    segments, as small pieces joining the partials are in the cubic close-packed partial view. They are drawn, and
    counted under that loop, not as loops of their own."""
    from .hcp_rim import parent_rule
    from .interface import composite_id
    rule = parent_rule(cascade)
    if rule == 'v25':
        return
    reach = WALL_REACH_A
    for cid, group in (cascade.get('loops') or {}).items():
        net = ((cascade.get('savi') or {}).get(cid) or {}).get('pieces_net')
        if net:
            for lp in group:
                lp['pieces_net'] = net
        free = [lp for lp in group if not lp.get('composite_child')]
        sheets_ = [lp for lp in free if lp.get('partial_of') and lp.get('layer_patch')]
        walls = [lp for lp in free if lp.get('partial_of') and not lp.get('layer_patch')]
        if not sheets_:
            # no accepted parent (option B, or option A where the field gives no lattice vector): the sheets one
            # contour was split into, and the small c, c+a or composite pieces of the cluster beside them
            sheets_ = [lp for lp in free if ((lp.get('layer_patch') or {}).get('sheet') or {}).get('of', 0) >= 2]
            if sheets_:
                least = min(int(lp.get('n_sia') or 0) for lp in sheets_)
                walls = [lp for lp in free if not lp.get('layer_patch') and lp.get('loop_type') == 'interstitial'
                         and (lp.get('composite') or lp.get('burgers_type') not in ('1/3<11-20>',))
                         and int(lp.get('n_sia') or 0) <= least]
        if not sheets_ or not walls:
            continue
        for lp in walls:
            P = np.asarray(lp.get('points'), float).reshape(-1, 3)
            if not len(P):
                continue
            xyz = P.mean(axis=0)

            def dist(sh):
                Q = np.asarray(sh.get('points'), float).reshape(-1, 3)
                if not len(Q):
                    return np.inf
                return float(min(np.min(np.linalg.norm(_wrap(Q - p, box), axis=1)) for p in P))
            tgt = min(sheets_, key=dist)
            if dist(tgt) > reach:
                continue
            lp['composite_child'] = dict(parent_composite=composite_id(cid, tgt), parent_loop_index=tgt.get('loop_index'),
                                         parent_cluster=cid, centroid=xyz.tolist(), role='tube_wall',
                                         distance_A=round(dist(tgt), 2), rule='HD-003 P7 ' + rule)
            summary.setdefault('attached', []).append(dict(cluster=_cid_key(cid), loop_index=lp.get('loop_index'),
                                                           to=composite_id(cid, tgt), length=float(lp.get('length') or 0.0),
                                                           n_sia=lp.get('n_sia')))


def undo_layer_patches(cascade):
    """Restore every contour that apply_layer_patches split, relabelled or divided; drop the decisions. Idempotent."""
    from .interface import composite_id
    s = cascade.pop('hcp_layer_patches', None)
    if not s:
        return False
    loops = cascade.get('loops') or {}
    for role, done in (('relabelled', s.get('relabelled') or {}), ('domains', s.get('domains') or {})):
        for lid, rec in done.items():
            idx = lid.rsplit(':', 1)[1]
            for lp in loops.get(rec['cluster_key']) or []:
                if str(lp.get('loop_index')) == idx and (lp.get('layer_patch') or {}).get('role') == role:
                    lp.pop('layer_patch', None)
                    lp.pop('whole_partial', None)
                    for k in rec.get('absent', ()):
                        lp.pop(k, None)
                    for k, v in rec['fields'].items():
                        if v is None and 'absent' not in rec:      # records of version 2.1: None = absent
                            lp.pop(k, None)
                        else:
                            lp[k] = v
    for lid, rep in (s.get('replaced') or {}).items():
        key = rep['cluster_key']
        group = loops.get(key)
        if group is None:
            continue
        ids = set(rep['patches'])
        keep = [lp for lp in group if composite_id(key, lp) not in ids]
        keep.insert(min(rep['position'], len(keep)), rep['loop'])
        group[:] = keep
        for other in group:
            ch = other.get('composite_child')
            if ch and (ch.get('layer_patch_from') or {}).get('parent_composite') == lid:
                frm = ch.pop('layer_patch_from')
                ch['parent_composite'] = frm['parent_composite']
                ch['parent_loop_index'] = frm['parent_loop_index']
    for group in loops.values():
        for lp in group:
            lp.pop('layer_patches', None)
    return True


def basal_habit(center):
    """Habit record for a patch contour: the basal plane through center, the mean position of the patch's sites.
    The contour code takes the periodic image of the outline nearest this centre, so it must lie on the patch:
    a centre at x = y = 0 moved every patch beyond half the box by one box length."""
    center = np.asarray(center, float).reshape(3)
    return {'normal': np.array([0.0, 0.0, 1.0]), 'center': center.copy(), 'confidence': 'high',
            'crystal_plane': {'family': '{0001}', 'type': 'basal'}, 'plane_indices': (0, 0, 0, 1),
            'angle_deviation': 0.0, 'rms_distance': 0.0}


def replay_record(cascade, **overrides):
    """Re-run the decision on a saved record (pickle dict) with the product's contour builder, after undoing
    any earlier pass. overrides: module thresholds (the keys of params()) for this call only. Downstream
    analyses that need the atom file (enclosures, partial tracks) are not re-run for the new patches; loop
    statistics are."""
    from .crystal_constants import get_nn_distances
    from .interface import analyze_loop_lengths, layer_patch_builder
    from .parent_directions import hcp_table
    g = globals()
    names = dict(r_col='R_COL', dz_c_tol='DZ_C_TOL', dz_half_tol='DZ_HALF_TOL', dz_any='DZ_ANY', stack_two='STACK_TWO',
                 stack_one='STACK_ONE', min_half='MIN_HALF', min_half_share='MIN_HALF_SHARE', min_patch='MIN_PATCH',
                 patch_xy='PATCH_XY', patch_dz_extra='PATCH_DZ_EXTRA', min_patch_cover='MIN_PATCH_COVER',
                 test_loop_types='TEST_LOOP_TYPES', split_mode='SPLIT_MODE', domain_sigma='DOMAIN_SIGMA',
                 domain_reach='DOMAIN_REACH', raster='RASTER', division_simplify='DIVISION_SIMPLIFY',
                 division_min='DIVISION_MIN', end_snap='END_SNAP', partition_jackknife='PARTITION_JACKKNIFE',
                 partition_drop='PARTITION_DROP', partition_hold='PARTITION_HOLD', extend_to_rim='EXTEND_TO_RIM',
                 evidence_min='EVIDENCE_MIN', sheet_gap='SHEET_GAP')
    saved = {v: g[v] for v in names.values()}
    try:
        for k, v in overrides.items():
            g[names[k]] = v
        undo_layer_patches(cascade)
        from .lines_misc import get_parent_table
        table = get_parent_table(cascade) or hcp_table(float(cascade['lat_param']), float(cascade['lat_c']))
        nn1 = get_nn_distances(cascade)[0] + 0.05
        from .contour_geometry import LOOP_ALPHA, LOOP_INFLATION
        build = layer_patch_builder(cascade, nn1, LOOP_ALPHA, LOOP_INFLATION)
        s = apply_layer_patches(cascade, build, table)
        s['replayed'] = True
        from .hcp_collective import apply_collective
        apply_collective(cascade)
        cascade['loop_stats'] = analyze_loop_lengths(cascade)
        return s
    finally:
        g.update(saved)
