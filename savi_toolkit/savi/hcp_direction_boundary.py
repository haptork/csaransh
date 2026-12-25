"""Fitted direction boundary inside a basal HCP composite: a display annotation, never a counted line.

Input is the saved record only: the saved SIA line axes inside the saved composite outline. The axes tilted
18 to 62 deg from c carry an in-plane unit vector u. The annotation is the one straight line that best splits
the outline into two sides with different mean u:

    S = nA nB / n * |mean_A(u) - mean_B(u)|^2      (between-side sum of squares; R2 = S / total)

maximised over every direction (5 deg steps) and offset with at least MIN_SIDE axes on each side.

  significance : the same maximum after shuffling u over the positions (N_PERM times) -> p
  sharpness    : along the line normal, a tanh step of width w against a linear change (residual ratio)
  constraint   : resampling the axes (N_BOOT times) -> spread of the line's position, direction and rim ends

'boundary' needs p <= 0.01, R2 >= 0.25, w <= 6 A and both ends within 8 A (68 %). Its ends are where the
fitted line leaves the outline; they do not locate a junction. Scope: basal composites only (plane within
5 deg of (0001)).

Step across a boundary (no circuit). Each saved line carries its snapped reading. A half-step h_k = c/2 + p_k
counts once for itself, and a (c+a)_k line, the zigzag row h_k + h_(k-1), counts one half for each of its two
half-steps. A side reads as its leading half-step if that reading survives resampling of the side's axes
(STABLE). The step is the difference of the two readings: c/2 cancels, and two half-steps 120 deg apart
differ by an <a> vector, 60 deg apart by a p vector. Any other difference is no single line.
  supported : the part of the fitted line where, within EXT_HALF along it and EXT_DEPTH across, both sides
              still read the same two half-steps (longest run, at least one window long), with the spread
              of its length and ends over resampled axes

Half-step domain interfaces (half_step_interfaces), the same readings without a straight line: each axis
takes the majority half-step of its neighbours within DOM_R (3D), equal neighbours join into domains of at
least MIN_SIDE axes, and two domains are in contact where their axes lie within DOM_PAIR of each other and
at most DZ_HALF c apart in height (vertical proximity of about one half-layer; it does not establish that the
two sit in one sheet). The contacts of a domain pair split into contiguous runs wherever neighbouring contact
midpoints are more than DOM_PAIR apart; each run of at least MIN_PAIRS contacts is one interface piece. A piece
reports its step (<a> or p only), its length along its principal direction, and p, the share of fields with
the readings shuffled over the positions that give a piece of that family at least as long.
Both are display annotations from the saved record: never counted.
"""
import math
from collections import Counter
from typing import Dict, List, Optional

import numpy as np

MIN_SIDE, N_PERM, N_BOOT = 8, 400, 300
ANGLES = np.radians(np.arange(0, 180, 5))
P_MAX, R2_MIN, W_MAX, END_MAX = 0.01, 0.25, 6.0, 8.0
WIDTHS = np.array([0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24])
TILT_MIN, TILT_MAX, BASAL_MAX_DEG, RIM_MARGIN = 18.0, 62.0, 5.0, 3.0
NAME = 'fitted direction boundary'
TIE = 1e-9
STABLE, N_BOOT_READ, N_BOOT_EXT = 0.9, 300, 200
EXT_HALF, EXT_DEPTH, EXT_MIN, EXT_STEP = 4.0, 8.0, 3, 0.5      # A, A, voting axes per side, A
DOM_R, DOM_PAIR, DZ_HALF, MIN_PAIRS, N_PERM_DOM = 1.4, 1.9, 0.6, 3, 200   # radii in a, height in c
STEP_NAMES = {'a': '1/3<11-20>', 'p': '1/3<1-100>'}
INTERFACE = 'half-step domain interface'


def _scores(X, U):
    """Best straight split. Returns (S, angle, offset, side mask).

    Neighbouring directions often give the same partition, and so the same score. The line then takes the
    middle direction of that run, which keeps the choice independent of rounding."""
    n = len(X)
    k = np.arange(MIN_SIDE, n - MIN_SIDE + 1)
    if not len(k):
        return (-1.0, 0.0, 0.0, None)
    per = []
    for th in ANGLES:
        s = X @ np.array([math.cos(th), math.sin(th)])
        o = np.argsort(s)
        cu = np.cumsum(U[o], axis=0)
        a = cu[k - 1] / k[:, None]
        b = (cu[-1] - cu[k - 1]) / (n - k)[:, None]
        S = k * (n - k) / n * np.sum((a - b) ** 2, axis=1)
        i = int(np.argmax(S))
        cut = (s[o[k[i] - 1]] + s[o[k[i]]]) / 2
        per.append((float(S[i]), float(th), float(cut), s > cut))
    scores = np.array([q[0] for q in per])
    top = int(np.argmax(scores))
    m = len(per)
    lo = hi = 0                                                 # the run of equal scores around the best, circular in direction
    while lo < m - 1 and scores[(top - lo - 1) % m] >= scores[top] - TIE:
        lo += 1
    while lo + hi < m - 1 and scores[(top + hi + 1) % m] >= scores[top] - TIE:
        hi += 1
    return per[(top + (hi - lo) // 2) % m]


def _null_maxima(X, U, perms):
    """Maximum split score of each shuffled field (positions fixed, directions permuted)."""
    n = len(X)
    k = np.arange(MIN_SIDE, n - MIN_SIDE + 1)
    out = np.zeros(len(perms))
    if not len(k):
        return out
    Up = U[perms]                                              # (P, n, 2)
    for th in ANGLES:
        o = np.argsort(X @ np.array([math.cos(th), math.sin(th)]))
        cu = np.cumsum(Up[:, o], axis=1)
        a = cu[:, k - 1] / k[None, :, None]
        b = (cu[:, -1:] - cu[:, k - 1]) / (n - k)[None, :, None]
        out = np.maximum(out, np.max(k * (n - k) / n * np.sum((a - b) ** 2, axis=2), axis=1))
    return out


def _ends(th, off, poly):
    from shapely.geometry import LineString
    nrm = np.array([math.cos(th), math.sin(th)])
    t = np.array([-nrm[1], nrm[0]])
    g = LineString([nrm * off - 500 * t, nrm * off + 500 * t]).intersection(poly)
    if g.is_empty:
        return None
    if hasattr(g, 'geoms'):
        g = max(g.geoms, key=lambda q: q.length)
    c = np.asarray(g.coords)
    return (c[0], c[-1]) if len(c) >= 2 else None


def _side(U):
    m = U.mean(axis=0)
    return dict(n=int(len(U)), azimuth_deg=round(math.degrees(math.atan2(m[1], m[0])) % 360, 0),
                resultant=round(float(np.hypot(*m)), 2))


# ---------------------------------------------------------------- half-step readings and the step between them
def _table(cascade):
    """(variant table, a, c) from the saved lattice constants, or None."""
    a = cascade.get('lat_param') or cascade.get('latticeConst') or cascade.get('lattice_const')
    c = cascade.get('lat_c') or cascade.get('latticeConstC') or cascade.get('lattice_const_c')
    if not a or not c:
        return None
    from .parent_directions import hcp_table
    tab = hcp_table(float(a), float(c))
    # votes of each reading: a half-step for itself; a zigzag row (c+a)_k = h_k + h_(k-1) half for each
    votes = {h: ((h, 1.0),) for h in tab.variants}
    votes.update({t: tuple((h, 0.5) for h in sorted(tab.variants) if t in tab.sets[h]) for t in tab.parents if t != '<c>'})
    return tab, float(a), float(c), votes


def _votes(names, halves_of):
    v = Counter()
    for nm in names:
        for h, w in halves_of.get(nm, ()):
            v[h] += w
    return v


def _lead(names, halves_of):
    v = _votes(names, halves_of)
    if not v:
        return None, 0.0
    top = sorted(v.items(), key=lambda q: (-q[1], q[0]))
    if len(top) > 1 and top[1][1] >= top[0][1] - TIE:
        return None, 0.0
    return top[0][0], top[0][1] / sum(v.values())


def _reading(names, halves_of, rng):
    h, share = _lead(names, halves_of)
    if h is None:
        return dict(half=None, share=0.0, stability=0.0)
    arr = np.asarray(names, dtype=object)
    same = sum(_lead(list(arr[rng.integers(0, len(arr), len(arr))]), halves_of)[0] == h for _ in range(N_BOOT_READ))
    return dict(half=h, share=round(share, 2), stability=round(same / N_BOOT_READ, 3))


def _step(hA, hB, tab, a):
    """Difference of two half-steps: <a>, p, or None (no single line)."""
    v = np.asarray(tab.variants[hA], float) - np.asarray(tab.variants[hB], float)
    m = float(np.linalg.norm(v))
    fam = 'a' if abs(m - a) < 0.05 * a else 'p' if abs(m - a / math.sqrt(3)) < 0.05 * a else None
    return dict(family=fam, name=STEP_NAMES.get(fam), vector=[round(float(x), 4) for x in v],
                azimuth_deg=round(math.degrees(math.atan2(v[1], v[0])) % 180, 0))


def _run(X, names, halves_of, nrm, off, u0, u1, hA, hB):
    """Longest run of positions along the line where both sides still read hA | hB. Returns (start, end) or None."""
    t = np.array([-nrm[1], nrm[0]])
    s, u = X @ nrm - off, X @ t
    pos = np.arange(u0, u1 + 1e-9, EXT_STEP)
    best, cur = (0, 0, 0), 0
    for i, p in enumerate(pos):
        w = np.abs(u - p) <= EXT_HALF
        A = [names[k] for k in np.where(w & (s <= 0) & (s >= -EXT_DEPTH))[0]]
        B = [names[k] for k in np.where(w & (s > 0) & (s <= EXT_DEPTH))[0]]
        ok = (sum(_votes(A, halves_of).values()) >= EXT_MIN and sum(_votes(B, halves_of).values()) >= EXT_MIN
              and _lead(A, halves_of)[0] == hA and _lead(B, halves_of)[0] == hB)
        cur = cur + 1 if ok else 0
        if cur > best[0]:
            best = (cur, i - cur + 1, i)
    if not best[0] or pos[best[2]] - pos[best[1]] < 2 * EXT_HALF:   # shorter than one window: not resolved
        return None
    return float(pos[best[1]]), float(pos[best[2]])


def _supported(X, names, halves_of, th, off, ref, hA, hB, z, rng):
    nrm = np.array([math.cos(th), math.sin(th)])
    t = np.array([-nrm[1], nrm[0]])
    u0, u1 = sorted([float(ref[0] @ t), float(ref[1] @ t)])
    r = _run(X, names, halves_of, nrm, off, u0, u1, hA, hB)
    if r is None:
        return None
    lens, e0, e1 = [], [], []
    n = len(X)
    for _ in range(N_BOOT_EXT):
        idx = rng.integers(0, n, n)
        rb = _run(X[idx], [names[k] for k in idx], halves_of, nrm, off, u0, u1, hA, hB)
        lens.append(rb[1] - rb[0] if rb else 0.0)
        if rb:
            e0.append(abs(rb[0] - r[0]))
            e1.append(abs(rb[1] - r[1]))
    q = lambda v: round(float(np.percentile(v, 68)), 1) if len(v) else None
    P = lambda p: [float(x) for x in nrm * off + t * p] + [z]
    return dict(points=[P(r[0]), P(r[1])], length=round(r[1] - r[0], 2),
                length_68=[round(float(np.percentile(lens, 16)), 1), round(float(np.percentile(lens, 84)), 1)],
                end_spread68=[q(e0), q(e1)], resolved_share=round(len(e0) / N_BOOT_EXT, 3))


def direction_boundary(cascade: Dict, cluster_id, loop: Dict, seed: int = 1) -> Optional[Dict]:
    """The annotation record for one composite, or None where the test does not apply."""
    comp = loop.get('composite') or {}
    plane = comp.get('plane') or {}
    if loop.get('burgers_type') != '||#' or plane.get('from_c_deg') is None or abs(float(plane['from_c_deg'])) > BASAL_MAX_DEG:
        return None
    from shapely.geometry import Polygon, Point
    pts = np.asarray(loop.get('points', []), float)
    if pts.ndim != 2 or len(pts) < 3:
        return None
    rim = pts[:, :2]
    poly = Polygon(rim).buffer(0)
    if hasattr(poly, 'geoms'):
        poly = max(poly.geoms, key=lambda q: q.area)
    if poly.is_empty:
        return None
    group = (cascade.get('lines') or {})
    group = group.get(cluster_id) or group.get(str(cluster_id)) or {}
    # every saved SIA line with an axis; 'isVac' on a line is its triad alignment grade (0, 1, 2), not a vacancy flag
    lines = [x for x in group.get('lines', []) if getattr(x.get('eq'), 't', None) is not None]
    if not lines:
        return None
    X = np.array([(np.asarray(x['eq'].r, float) + np.asarray(x['eq'].r2, float)) / 2 for x in lines])[:, :2]
    T = np.array([x['eq'].t for x in lines], float)
    lattice = _table(cascade)
    names = _saved_readings(lines, lattice)
    inside = np.array([poly.distance(Point(p)) <= RIM_MARGIN for p in X])
    X, T, names = X[inside], T[inside], names[inside]
    if not len(X):
        return None
    T = T * np.where(T[:, 2] < 0, -1, 1)[:, None]               # axes are undirected: point them along +c
    tilt = np.degrees(np.arccos(np.clip(T[:, 2], -1, 1)))
    az = np.arctan2(T[:, 1], T[:, 0])
    tilted = (tilt >= TILT_MIN) & (tilt <= TILT_MAX)
    out = dict(name=NAME, counted=False, burgers=None, axes=int(len(X)), tilted_axes=int(tilted.sum()))
    if tilted.sum() < 3 * MIN_SIDE:
        return dict(out, verdict='not applicable', reason='too few tilted axes for an in-plane field')
    X, az, names = X[tilted], az[tilted], list(names[tilted])
    U = np.c_[np.cos(az), np.sin(az)]
    n = len(X)
    rng = np.random.default_rng(seed)
    S, th, off, side = _scores(X, U)
    total = float(np.sum((U - U.mean(axis=0)) ** 2))
    r2 = S / total if total else 0.0
    null = _null_maxima(X, U, np.array([rng.permutation(n) for _ in range(N_PERM)]))
    p = float((np.sum(null >= S) + 1) / (N_PERM + 1))
    ref = _ends(th, off, poly)
    if ref is None:
        return dict(out, verdict='not applicable', reason='fitted line misses the outline')
    A, B = _side(U[~side]), _side(U[side])
    change = abs((A['azimuth_deg'] - B['azimuth_deg'] + 180) % 360 - 180)
    # sharpness along the normal
    nrm = np.array([math.cos(th), math.sin(th)])
    s = X @ nrm - off
    e = U[side].mean(axis=0) - U[~side].mean(axis=0)
    e = e / (np.hypot(*e) + 1e-12)
    g = U @ e

    def rss(col):
        M = np.c_[np.ones(n), col]
        coef, *_ = np.linalg.lstsq(M, g, rcond=None)
        return float(np.sum((g - M @ coef) ** 2))
    steps = np.array([rss(np.tanh(s / w)) for w in WIDTHS])
    width = float(WIDTHS[int(np.argmin(steps))])
    linear = rss(s)
    # constraint: resample the axes
    d0, d1, dth, dof = [], [], [], []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        _S, thb, offb, _m = _scores(X[idx], U[idx])
        eb = _ends(thb, offb, poly)
        if eb is None:
            continue
        a, b = eb
        if np.dot(b - a, ref[1] - ref[0]) < 0:
            a, b = b, a
        d0.append(np.hypot(*(a - ref[0])))
        d1.append(np.hypot(*(b - ref[1])))
        dth.append(abs((math.degrees(thb - th) + 90) % 180 - 90))
        dof.append(abs(float(((a + b) / 2 - (ref[0] + ref[1]) / 2) @ nrm)))
    q = lambda v: float(np.percentile(v, 68)) if len(v) else float('inf')
    ends = (q(d0), q(d1))
    strong = p <= P_MAX and r2 >= R2_MIN                         # on the unrounded statistics
    verdict = ('boundary' if strong and width <= W_MAX and max(ends) <= END_MAX
               else 'direction change, not localized' if strong else 'no boundary')
    z = float((plane.get('origin') or [0, 0, np.mean(pts[:, 2])])[2])
    out.update(verdict=verdict, points=[[float(ref[0][0]), float(ref[0][1]), z], [float(ref[1][0]), float(ref[1][1]), z]],
               length=round(float(np.hypot(*(ref[1] - ref[0]))), 2), p=round(p, 4), r2=round(r2, 3),
               direction_change_deg=round(change, 0), sides=[A, B], step_width=width,
               step_over_linear=round(min(steps) / linear, 2) if linear else None,
               position_spread68=round(q(dof), 1), end_spread68=[round(ends[0], 1), round(ends[1], 1)],
               direction_spread68_deg=round(q(dth), 0),
               statement='Fitted from the saved SIA axis directions. No Burgers vector is measured on it, and its '
                         'ends are where the fitted line leaves the outline, not located junctions. Not counted.')
    if verdict == 'boundary':
        out['step'] = _boundary_step(X, names, side, th, off, ref, z, lattice, rng)
        if out['step'].get('family'):
            out['statement'] = ('Fitted from the saved SIA axis directions. The step is the difference of the two sides\' '
                                'half-step readings, not a circuit; the supported part is where both sides still read '
                                'them. Not counted.')
    return out


def _saved_readings(lines, lattice):
    """Snapped reading of each saved line in the HCP table (None where unsnapped or no lattice constants)."""
    if lattice is None:
        return np.array([None] * len(lines), dtype=object)
    from .parent_directions import line_reading
    out = np.empty(len(lines), dtype=object)
    for i, x in enumerate(lines):
        try:
            out[i] = line_reading(x.get('forceAlign'), lattice[0])
        except Exception:                                       # a malformed saved reading is an unread line
            out[i] = None
    return out


def _boundary_step(X, names, side, th, off, ref, z, lattice, rng):
    """Half-step reading of each side, their difference, and where along the line it holds."""
    if lattice is None:
        return dict(family=None, reason='no lattice constants in the record')
    tab, a, _c, votes = lattice
    A = _reading([names[i] for i in np.where(~side)[0]], votes, rng)
    B = _reading([names[i] for i in np.where(side)[0]], votes, rng)
    rec = dict(sides=[A, B])
    if A['half'] is None or B['half'] is None:
        return dict(rec, family=None, reason='a side has no leading half-step reading')
    if min(A['stability'], B['stability']) < STABLE:
        return dict(rec, family=None, reason='a side reading does not survive resampling')
    if A['half'] == B['half']:
        return dict(rec, family=None, reason='both sides read the same half-step')
    rec.update(_step(A['half'], B['half'], tab, a))
    if rec['family'] is None:
        return dict(rec, reason='the two half-steps differ by no single line')
    sup = _supported(X, names, votes, th, off, ref, A['half'], B['half'], z, rng)
    rec['supported'] = sup
    if sup is None:
        rec['reason'] = 'the step does not hold along one window of the line'
    return rec


# ---------------------------------------------------------------- half-step domains and the interfaces between them
def _domains(X3, names, votes, a, c, want=False):
    """Interfaces between half-step domains. Returns a list of (family, step, halves, sizes, midpoints, dz)."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(X3)
    tree = cKDTree(X3)
    smooth = []
    for i in range(n):
        v = _votes([names[j] for j in tree.query_ball_point(X3[i], DOM_R * a)], votes)
        tot = sum(v.values())
        h, m = max(v.items(), key=lambda q: (q[1], q[0])) if v else (None, 0.0)
        smooth.append(h if tot and m / tot > 0.5 else None)
    pairs = np.array(sorted(tree.query_pairs(DOM_R * a)), dtype=int).reshape(-1, 2)
    same = np.array([smooth[i] is not None and smooth[i] == smooth[j] for i, j in pairs], dtype=bool)
    P = pairs[same] if len(pairs) else pairs
    g = coo_matrix((np.ones(len(P)), (P[:, 0], P[:, 1])), shape=(n, n)) if len(P) else coo_matrix((n, n))
    _, lab = connected_components(g, directed=False)
    size = Counter(lab[i] for i in range(n) if smooth[i] is not None)
    dom = np.array([lab[i] if smooth[i] is not None and size[lab[i]] >= MIN_SIDE else -1 for i in range(n)])
    found = {}
    for i, j in sorted(tree.query_pairs(DOM_PAIR * a)):
        if dom[i] < 0 or dom[j] < 0 or dom[i] == dom[j] or abs(X3[i, 2] - X3[j, 2]) > DZ_HALF * c:
            continue
        found.setdefault(tuple(sorted((dom[i], dom[j]))), []).append((i, j))
    return smooth, dom, size, found


def _interface_length(M):
    c0 = M.mean(axis=0)
    d = np.linalg.eigh(np.cov((M - c0).T))[1][:, -1] if len(M) > 2 else np.array([1.0, 0.0])
    s = (M - c0) @ d
    return float(s.max() - s.min()), c0 + d * s.min(), c0 + d * s.max()


def _contact_runs(M3, gap):
    """Index sets of contiguous contact runs: midpoints joined when within `gap` of each other (3D)."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(M3)
    P = np.array(sorted(cKDTree(M3).query_pairs(gap)), dtype=int).reshape(-1, 2)
    g = coo_matrix((np.ones(len(P)), (P[:, 0], P[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    return [np.where(lab == k)[0] for k in sorted(set(lab))]


def half_step_interfaces(cascade: Dict, cluster_id, loop: Dict, seed: int = 1) -> Optional[List[Dict]]:
    """Interfaces with an <a> or p step between half-step domains of a basal composite, or None where not tested."""
    comp = loop.get('composite') or {}
    plane = comp.get('plane') or {}
    if loop.get('burgers_type') != '||#' or plane.get('from_c_deg') is None or abs(float(plane['from_c_deg'])) > BASAL_MAX_DEG:
        return None
    lattice = _table(cascade)
    if lattice is None:
        return None
    tab, a, c, votes = lattice
    from shapely.geometry import Polygon, Point
    pts = np.asarray(loop.get('points', []), float)
    if pts.ndim != 2 or len(pts) < 3:
        return None
    poly = Polygon(pts[:, :2]).buffer(0)
    group = (cascade.get('lines') or {})
    group = group.get(cluster_id) or group.get(str(cluster_id)) or {}
    lines = [x for x in group.get('lines', []) if getattr(x.get('eq'), 't', None) is not None]
    if not lines or poly.is_empty:
        return None
    X3 = np.array([(np.asarray(x['eq'].r, float) + np.asarray(x['eq'].r2, float)) / 2 for x in lines])
    T = np.array([x['eq'].t for x in lines], float)
    T = T * np.where(T[:, 2] < 0, -1, 1)[:, None]
    tilt = np.degrees(np.arccos(np.clip(T[:, 2], -1, 1)))
    keep = (np.array([poly.distance(Point(p)) <= RIM_MARGIN for p in X3[:, :2]]) & (tilt >= TILT_MIN) & (tilt <= TILT_MAX))
    X3, names = X3[keep], list(_saved_readings(lines, lattice)[keep])
    if len(X3) < 2 * MIN_SIDE:
        return []

    def interfaces(nm):
        smooth, dom, size, found = _domains(X3, nm, votes, a, c)
        res = []
        for (di, dj), prs in found.items():
            if len(prs) < MIN_PAIRS:
                continue
            hi = smooth[int(np.where(dom == di)[0][0])]
            hj = smooth[int(np.where(dom == dj)[0][0])]
            st = _step(hi, hj, tab, a)
            if st['family'] is None:
                continue
            M3 = np.array([(X3[i] + X3[j]) / 2 for i, j in prs])
            for run in _contact_runs(M3, DOM_PAIR * a):          # a gap wider than the contact scale splits a piece
                if len(run) < MIN_PAIRS:
                    continue
                L, e0, e1 = _interface_length(M3[run, :2])
                res.append(dict(st, halves=[hi, hj], domain_sizes=[int(size[di]), int(size[dj])], pairs=len(run), length=L,
                                ends=(e0, e1), z=float(np.median(M3[run, 2])),
                                dz=float(np.median([abs(X3[prs[k][0], 2] - X3[prs[k][1], 2]) for k in run]))))
        return res

    found = interfaces(names)
    if not found:
        return []
    rng = np.random.default_rng(seed)
    longest = {'a': [], 'p': []}
    for _ in range(N_PERM_DOM):
        perm = rng.permutation(len(names))
        r = interfaces([names[k] for k in perm])
        for f in longest:
            longest[f].append(max([q['length'] for q in r if q['family'] == f] or [0.0]))
    out = []
    for q in sorted(found, key=lambda q: -q['length']):
        e0, e1 = q['ends']
        z = round(q['z'], 2)
        p = (np.sum(np.array(longest[q['family']]) >= q['length']) + 1) / (N_PERM_DOM + 1)
        out.append(dict(name=INTERFACE, counted=False, burgers=None, family=q['family'], step_name=q['name'],
                        vector=q['vector'], azimuth_deg=q['azimuth_deg'], halves=q['halves'], domain_sizes=q['domain_sizes'],
                        pairs=q['pairs'], length=round(q['length'], 2), z=z, dz=round(q['dz'], 2), p=round(float(p), 4),
                        points=[[float(e0[0]), float(e0[1]), z], [float(e1[0]), float(e1[1]), z]],
                        statement='One contiguous run of contacts between two half-step domains of the saved line '
                                  'readings. The step is the difference of the two half-steps, not a circuit; the ends '
                                  'are the extent of the contacts, not located junctions. Not counted.'))
    return out
