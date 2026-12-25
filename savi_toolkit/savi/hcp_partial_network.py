"""HCP partial network: the measured partial lines of a cluster as one linked set of lines.

Partial mode measures each partial station by station. The measured path hops from atom row to atom row, one
line can be measured twice (by the field scan and by bond circuits, or along two scan axes), and paths end where
their scan ends, short of the line they meet. This module turns the measured paths of a cluster into a network:

  1. every path is oriented along its scan axis, the line sense its Burgers vector is given for;
  2. it is fitted by one smooth curve, the smoothest cubic spline that stays within NETWORK_HOP_A (rms) of its
     stations with its ends kept. The stations of a line traced by circuits hop from one face of the atom mesh
     to the next; measured on the 5 nm c+a loop the length of a line stops falling once the curve is allowed
     that much (HD-005 evidence, ca5_smoothing.txt), so what is removed is the hop, not the line's own shape;
  3. two paths with the same Burgers vector (up to line sense) that lie within NETWORK_NEAR_A of each other are
     one line where they overlap: a path covered over NETWORK_COVER of its length is that line seen a second
     time, and of it only a stretch that runs on beyond an end of the other is kept; a path covered in part
     keeps its stretches beyond the other (bond-circuit paths are kept before field paths, longer before
     shorter). A field track of a line with c/2 lies up to NETWORK_TRACK_A from the circuit path of that line
     (the field reads what a circle of up to 2.75 a round the station holds; measured on the 5 nm c+a loop the
     two lie 0.8 to 2.9 a apart) and reads its vector or that vector and a p line beside the core: a track
     that close over NETWORK_COVER of its length is that line seen by the field, and the circuit path is kept;
  4. ends within NETWORK_NODE_A of each other meet at a node; two ends at a node that carry one Burgers vector
     in continuing sense are one line;
  4b. a c/2+p or c/2 line that runs beside a c+p line (within NETWORK_PAIR_A over NETWORK_COVER of its length,
     and c+p less its vector is the other partial) is that c+p line resolved into its two partials there: it
     is kept as detail (`resolved_of`) and takes no part in the nodes or in the length. The same holds for a
     field track beside a circuit line of a vector the circuits read where two lines are closer than one mesh
     cell (FIELD_PAIRS: c = c/2 + c/2, a = p + p', c/2+a = c/2+p + p', and with one p twice): the field reads
     the two apart, the circuits read them as one line, and the line is counted once. A partial that runs on
     from the end of the c+p line (more than half of it is nearest to that end) is a line of its own: there
     the c+p line ends in its two partials. A partial that joins nothing is tested once more against the c+p
     lines as completed in step 7 (at least half of it beside one);
  5. at every node the Burgers vectors are summed, into the node positive: zero where the measured lines
     conserve it, otherwise the vector of the arm that was not measured;
  6. what is left open within NETWORK_GAP_A is joined where the Burgers vectors allow it, nearest first, and
     marked inferred with its length kept apart: (a) two open items whose left-over vectors cancel (two free
     ends: the line continues across the gap; a free end and a node: the line reaches the node; two nodes where
     measured ends meet: an inferred line between them carrying the left-over vector; a node made across a gap
     and another node: one junction, since which end pairs off with which was not measured); then (b) two free
     ends whose left-over is one named vector (NETWORK_BRIDGE_ARMS) meet at a node between them, which is open
     for (a) again. When nothing is left within NETWORK_GAP_A, two open items whose left-over vectors cancel
     are joined up to NETWORK_REACH_A apart. Then (c) a free end joins a node or another free end without
     cancelling it where a third open item within reach cancels what the two leave (three lines of a junction
     of which the measurement ends short). A node further than NETWORK_GAP_A from another node is never merged
     with it: the two get the line between them that was not measured (`links`), and only after every
     measured end (of a line, not of a stub) that closes a junction within the same reach. When no more than
     NETWORK_LAST_ITEMS items are left open in the cluster, the reach is NETWORK_LAST_A (a line that meets
     nothing at either end is closed in itself and is not one of these items). A line whose own two ends stand
     no more than NETWORK_GAP_A apart is a ring measured all but there, where it is NETWORK_RING times as long
     as the gap. Two free ends whose vectors cancel are joined at any distance where a field track that is the
     detail of one of their lines (step 4b) runs from one to the other: the field measures the line across
     the gap where the circuits do not. The free ends of a
     path shorter than NETWORK_STUB_A that meets nothing at either end join only where the vectors cancel;
  7. every line is fitted once more as one smooth curve that ends on its nodes, so the lines of a node meet in
     a point; the stretch of a line beyond its last station is inferred and its length is kept apart
     (`inferred_length`). A resolved partial (4b) is closed onto its c+p line at both ends, where the two
     partials are no longer told apart;
  8. a path shorter than NETWORK_STUB_A that joins nothing at either end is a fragment: it is kept and drawn
     slim, and it is not a line of the count;
  9. traced paths (`traced`): the circuit tracer follows more lines than it reports, those whose circuits close
     on a partial vector but for which the phase check fails (it crosses the fault a line with c/2 bounds).
     They are added after the measured paths, so each adds only what lies beyond the measured lines, and a
     traced path stays where it connects to a measured line, through a node, a join of step 6 or a field
     track of step 3, or where it is at least NETWORK_STUB_A long (`unconnected`: a false closure from one wrong
     bond is a ring of a few Angstrom round that bond, not a line of three lattice spacings); the others are
     left out (`left_out`). Their length is kept apart (`traced_length`);
 10. every end that meets nothing keeps the reason its path stopped there (`end_causes`): the circuit tracer
     stops at atoms it cannot read (no twelve close-packed neighbours: a core or a disordered patch), at the edge
     of its atom window, or in a cell whose closure it does not follow; a field track stops where its scan does.

Nothing is added beyond these joins. Lengths are those of the fitted curves, each line once, with the inferred
part stated. The measured paths stay in the record.

The parent loop (`parent_rim`). A loop read c or c+a whose cluster has measured lines with a c component is, along
those lines, the loop in partials: there the lines are its report. Its rim is the loop's own line only where no
such line runs within NETWORK_PAIR_A of it; a stretch of that kind shorter than NETWORK_STUB_A is a gap in the
measurement of the partials. So a loop and its partials are never both counted over the same stretch.
"""
import os
from typing import Dict, List, Optional
import numpy as np
from scipy.interpolate import splev, splprep

NETWORK_WINDOW_A = 2.0     # running-mean window of `smooth` (used where a spline cannot be fitted), in units of a
NETWORK_HOP_A = 0.4        # a fitted line stays within this (rms) of its stations, in units of a
NETWORK_REACH_A = 6.0      # two open items whose left-over vectors cancel are joined up to this far, in units of a
NETWORK_LAST_A = 12.0      # the same while no more than NETWORK_LAST_ITEMS items are open in the cluster (full set: 12 and 14 give the same; 10 leaves one c+a stretch open)
NETWORK_DRAW_A = 0.75      # spacing of the points a line is drawn through, in units of a
NETWORK_NEAR_A = 0.75      # two paths of one Burgers vector closer than this are one line there, in units of a
NETWORK_COVER = 0.6        # fraction of a path lying that close for it to be the same line throughout
NETWORK_MIN_A = 1.0        # shortest stretch kept when a path is trimmed, in units of a
NETWORK_NODE_A = 1.0       # ends closer than this meet at a node, in units of a
NETWORK_STUB_A = 3.0       # lines shorter than this are not bridged, in units of a
NETWORK_GAP_A = 3.5        # two free ends closer than this are bridged, in units of a
NETWORK_BRIDGE_ARMS = ('p', 'c/2', 'c/2+p', 'c+p', 'a', 'c', 'c+a')   # left-over vectors two free ends may meet with
NETWORK_PAIR_A = 4.5       # a partial this close to a c+p line is one of the two it is resolved into, in units of a
NETWORK_TRACK_A = 3.5      # a field track of a line with c/2 lies this close to the circuit path of that line, in units of a
NETWORK_SIMPLIFY_A = 0.08  # the drawn line stays within this of the smoothed one, in units of a
NETWORK_LAST_ITEMS = 3     # NETWORK_LAST_A holds while no more than this many items are open in the cluster
NETWORK_RING = 3.0         # a line closes on itself across a gap where it is this many times as long as the gap
NETWORK_RIM_A = 3.0        # a line this close to the contour of an a loop runs along that loop's rim, in units of a (1.5 to 3
                           # change one control state of 505; a 50 keV cascade counted 67 A of a rim twice at 1.5)
# A line and the two partials it is resolved into where they run beside it (step 4b): {line: {partial: the other}}.
RESOLVED_PAIRS = {'c+p': {'c/2': 'c/2+p', 'c/2+p': 'c/2'}}
# The same for the vectors the circuit tracer reads where two lines are closer than one mesh cell; the field scan
# reads the two apart. Only a field track beside such a circuit line is its detail (full set: a 5 nm c loop is one
# c line by circuits, 161 A, and two c/2 tracks of the field, 269 A, on the two layers of the same rim).
FIELD_PAIRS = {'c': {'c/2': 'c/2'}, 'a': {'p': 'p'}, '2p': {'p': 'p'}, 'c/2+a': {'c/2+p': 'p', 'p': 'c/2+p'},
               'c/2+2p': {'c/2+p': 'p', 'p': 'c/2+p'}}
VERSION = 'hcp partial network 3.1'


def _arc(P):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]


def path_length(P) -> float:
    P = np.asarray(P, float)
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0


def _resample(P, ds):
    s = _arc(P)
    if s[-1] <= 0:
        return P[:1].copy()
    t = np.linspace(0.0, s[-1], max(int(np.ceil(s[-1] / ds)), 1) + 1)
    return np.column_stack([np.interp(t, s, P[:, k]) for k in range(3)])


def smooth(points, window: float):
    """Running mean over `window` of path length; the window shrinks towards the ends, which stay in place."""
    P = np.asarray(points, float).reshape(-1, 3)
    if len(P) < 3 or path_length(P) <= window / 4:
        return P.copy()
    Q = _resample(P, window / 8.0)
    s = _arc(Q)
    total = np.vstack([np.zeros(3), np.cumsum(Q, axis=0)])
    out = np.empty_like(Q)
    for m in range(len(Q)):
        h = min(window / 2.0, s[m], s[-1] - s[m])
        lo = int(np.searchsorted(s, s[m] - h - 1e-9, 'left'))
        hi = int(np.searchsorted(s, s[m] + h + 1e-9, 'right'))
        out[m] = (total[hi] - total[lo]) / (hi - lo)
    return out


def fit_line(points, tol: float, start=None, end=None, ds: float = 0.4, closed: bool = False):
    """The smoothest cubic spline that stays within `tol` (rms) of `points`, sampled every `ds`. Its ends are the
    first and last point, or `start` and `end` where given (a node the line runs on to: the straight stretch to
    it is fitted with the stations). The ends are met exactly by a shift that fades out over 8 `tol` along the
    line, so the curve does not hook towards a single station. Falls back to the running mean where a spline
    cannot be fitted (fewer than five distinct points). `closed`: the points are a ring (the last is the first
    again); the spline is periodic and the result ends on its first point."""
    P = np.asarray(points, float).reshape(-1, 3)
    if closed:
        ring = P[:-1] if len(P) > 1 and np.linalg.norm(P[0] - P[-1]) < 1e-6 else P
        ring = ring[np.r_[True, np.linalg.norm(np.diff(ring, axis=0), axis=1) > 1e-6]] if len(ring) > 1 else ring
        if len(ring) < 5:
            return np.vstack([ring, ring[:1]])
        Q = None
        try:
            R = np.vstack([ring, ring[:1]])
            tck, _ = splprep(R.T, w=np.full(len(R), 1.0 / max(tol, 1e-6)), s=float(len(R)), k=3, per=True)
            Q = np.column_stack(splev(np.linspace(0.0, 1.0, max(int(path_length(R) / ds), 8) * 2), tck))
            if not np.isfinite(Q).all():
                Q = None
        except Exception:
            Q = None
        if Q is None:                                          # running mean round the ring
            n, half = len(ring), max(int(2.0 * tol / max(path_length(ring) / len(ring), 1e-6)), 1)
            Q = np.array([ring[np.arange(i - half, i + half + 1) % n].mean(axis=0) for i in range(n)])
            Q = np.vstack([Q, Q[:1]])
        Q[-1] = Q[0]
        Q = _resample(Q, ds)
        # the smoothest ring within `tol` of the stations is a smaller ring: keep the stations' mean distance from
        # their centre, so that smoothing takes the zigzag away and not the size
        centre = ring.mean(axis=0)
        r0, r1 = np.linalg.norm(ring - centre, axis=1).mean(), np.linalg.norm(Q[:-1] - centre, axis=1).mean()
        if r1 > 1e-6:
            Q = centre + (Q - centre) * (r0 / r1)
        Q[-1] = Q[0]
        return Q
    step = float(np.median(np.linalg.norm(np.diff(P, axis=0), axis=1))) if len(P) > 1 else ds
    step = min(max(step, 0.25), 1.0)

    def run(p, q):                                            # points from p towards q, without q
        n = int(np.linalg.norm(q - p) / step)
        return p + (q - p) * (np.arange(n) / max(n, 1))[:, None] if n > 0 else np.empty((0, 3))
    if start is not None and len(P):
        P = np.vstack([run(np.asarray(start, float), P[0]), P]) if np.linalg.norm(P[0] - start) > 1e-6 else P
        P[0] = start
    if end is not None and len(P):
        P = np.vstack([P, run(np.asarray(end, float), P[-1])[::-1]]) if np.linalg.norm(P[-1] - end) > 1e-6 else P
        P[-1] = end
    P = P[np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]] if len(P) > 1 else P
    if len(P) < 3:
        return P.copy()
    first, last = P[0].copy(), P[-1].copy()
    Q = None
    if len(P) >= 5 and path_length(P) >= 2 * ds:
        try:
            tck, _ = splprep(P.T, w=np.full(len(P), 1.0 / max(tol, 1e-6)), s=float(len(P)), k=3)
            Q = np.column_stack(splev(np.linspace(0.0, 1.0, max(int(path_length(P) / ds), 8) * 2), tck))
            if not np.isfinite(Q).all():
                Q = None
        except Exception:
            Q = None
    if Q is None:
        Q = smooth(P, 4.0 * tol)
    Q = _resample(Q, ds)
    arc = _arc(Q)
    fade = min(8.0 * tol, arc[-1] / 2.0) or 1.0

    def taper(x):
        return np.where(x < 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip(x, 0.0, 1.0))), 0.0)[:, None]
    Q = Q + (first - Q[0]) * taper(arc / fade) + (last - Q[-1]) * taper((arc[-1] - arc) / fade)
    Q[0], Q[-1] = first, last
    return Q


FAMILY_TYPE = {'p': '1/3<10-10>', 'c+a': '1/3<11-23>', 'c': '<0001>', 'a': '1/3<11-20>'}   # others keep their name


def simplify(P, eps: float):
    """Ramer-Douglas-Peucker: the fewest points of P whose polyline stays within eps of it."""
    P = np.asarray(P, float)
    if len(P) < 3:
        return P.copy()
    keep = np.zeros(len(P), bool)
    keep[[0, -1]] = True
    stack = [(0, len(P) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        d = P[j] - P[i]
        n2 = float(d @ d)
        v = P[i + 1:j] - P[i]
        off = v - np.outer(v @ d / n2, d) if n2 > 0 else v
        dist = np.linalg.norm(off, axis=1)
        k = int(dist.argmax())
        if dist[k] > eps:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return P[keep]


def _count(items):
    out = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


def _distance(P, Q):
    """Distance of every point of P to the nearest point of the (densely sampled) path Q."""
    return np.sqrt(((P[:, None, :] - Q[None, :, :]) ** 2).sum(-1)).min(axis=1)


def _same_vector(b1, b2, tol=0.2):
    return bool(np.linalg.norm(b1 - b2) < tol or np.linalg.norm(b1 + b2) < tol)


def vector_name(b, a: float, c: float, tol: float = 0.25) -> str:
    """Family of a Burgers vector (Angstrom) of the HCP lattice; '0' for none, 'other' when not a listed one."""
    b = np.asarray(b, float)
    basal, axial = float(np.hypot(b[0], b[1])), abs(float(b[2]))
    table = (('0', 0.0, 0.0), ('p', a / np.sqrt(3), 0.0), ('a', a, 0.0), ('c/2', 0.0, c / 2), ('c', 0.0, c),
             ('c/2+p', a / np.sqrt(3), c / 2), ('(c+a)/2', a / 2, c / 2), ('c+p', a / np.sqrt(3), c), ('c+a', a, c),
             ('c/2+a', a, c / 2), ('2p', a * 2 / np.sqrt(3), 0.0), ('c/2+2p', a * 2 / np.sqrt(3), c / 2),
             ('1/2<10-10>', a * np.sqrt(3) / 2, 0.0), ('a+p', a * np.sqrt(7.0 / 3.0), 0.0))
    for name, x, z in table:
        if abs(basal - x) < tol and abs(axial - z) < tol:
            return name
    return 'other'


def build_network(branches: List[Dict], a: float, c: Optional[float] = None, traced: Optional[List[Dict]] = None) -> Dict:
    """The network of the measured partial paths `branches` (one cluster). See the module text for the steps.

    Each branch needs `points` (N x 3), `burgers_vector` and `burgers_type`; `scan_axis`, `status` and `line_id`
    are used when present. `traced`: paths the circuit tracer followed that have no second check (step 9); they
    are part of the network only where they connect to a measured line. Returns dict(version, lines, nodes,
    links, length, inferred_length, traced_length, absorbed, left_out, parameters)."""
    window, near, node_r, hop = NETWORK_WINDOW_A * a, NETWORK_NEAR_A * a, NETWORK_NODE_A * a, NETWORK_HOP_A * a
    ds = window / 8.0
    raw, raw_ends = [], []
    for only_traced, group in ((False, branches), (True, traced or [])):
        for k, br in enumerate(group):
            P = np.asarray(br.get('points', []), float)
            b = np.asarray(br.get('burgers_vector', []), float)
            if P.ndim != 2 or P.shape[1:] != (3,) or len(P) < 2 or b.shape != (3,) or not np.isfinite(P).all() or not np.isfinite(b).all():
                continue
            axis = br.get('scan_axis')
            # a ring the circuits follow all the way round (its Burgers vector is given for the sense of its first
            # step along the scan axis): a line without ends
            ring = bool(br.get('closed')) and len(P) > 3 and np.linalg.norm(P[0] - P[-1]) < 1e-6
            if axis is not None and (P[1, int(axis)] < P[0, int(axis)] if ring else P[-1, int(axis)] < P[0, int(axis)]):
                P = P[::-1]                              # the Burgers vector is given for the sense of the scan axis
            S = fit_line(P, hop, closed=ring)
            circuits = br.get('status') == 'bond_circuit_measured' or br.get('method') == 'reciprocal_bond_circuits'
            causes = list(br.get('end_causes') or ([None, None] if circuits else ['field scan ends', 'field scan ends']))
            if not np.allclose(S[0], np.asarray(br['points'], float)[0]):
                causes = causes[::-1]                    # the path was turned to the sense of its scan axis
            if not ring:
                raw_ends.extend([(S[0], causes[0], circuits), (S[-1], causes[1], circuits)])
            raw.append(dict(ids=[f't{k}' if only_traced else br.get('line_id', k)], family=br.get('burgers_type') or 'partial',
                            b=b, P=S, closed=ring, traced=only_traced, traced_length=path_length(S) if only_traced else 0.0,
                            bond=br.get('status') == 'bond_circuit_measured' or br.get('method') == 'reciprocal_bond_circuits',
                            measured_length=path_length(P), also=[]))
    # circuit paths with their second check first, then traced ones (which add only what lies beyond them), then
    # field tracks
    order = sorted(range(len(raw)), key=lambda i: (2 if not raw[i]['bond'] else 1 if raw[i]['traced'] else 0,
                                                   -path_length(raw[i]['P'])))

    def half(b):                                         # a Burgers vector with a c/2 component
        return bool(c) and 0.2 < abs(b[2]) < 0.75 * c
    lines, absorbed = [], []
    for i in order:
        cand = [raw[i]]
        for kept in list(lines):
            nxt = []
            for ln in cand:
                if not ln['bond'] and kept['bond'] and half(ln['b']) and half(kept['b']):
                    # a field track of a line with c/2 beside the circuit path of such a line: the field reads what
                    # its probe circle holds, the same vector or that vector and a p line beside the core
                    R, Q = _resample(ln['P'], ds), _resample(kept['P'], ds)
                    cover = float((_distance(R, Q) < NETWORK_TRACK_A * a).mean())
                    sense = 1.0 if np.linalg.norm(Q - R[-1], axis=1).argmin() >= np.linalg.norm(Q - R[0], axis=1).argmin() else -1.0
                    rest = ln['b'] - sense * kept['b']
                    if cover >= NETWORK_COVER and (np.linalg.norm(rest) < 0.2 or vector_name(rest, a, c) == 'p'):
                        kept['also'] += ln['ids']
                        kept['traced'], kept['traced_length'] = False, 0.0    # seen by the field as well
                        absorbed.append(dict(ids=ln['ids'], into=kept['ids'], cover=round(cover, 2), field_track=True,
                                             field_reads=vector_name(ln['b'], a, c), differs_by_p=bool(np.linalg.norm(rest) >= 0.2)))
                        continue
                if not _same_vector(ln['b'], kept['b']):
                    nxt.append(ln)
                    continue
                R, Q = _resample(ln['P'], ds), _resample(kept['P'], ds)
                D = np.sqrt(((R[:, None, :] - Q[None, :, :]) ** 2).sum(-1))
                close, at = D.min(axis=1) < near, D.argmin(axis=1)
                if not close.any():
                    nxt.append(ln)
                    continue
                again = close.mean() >= NETWORK_COVER              # that line seen a second time
                if again:
                    kept['also'] += ln['ids']
                edges = np.flatnonzero(np.diff(np.r_[True, close, True].astype(int)))   # runs away from the kept line
                for lo, hi in zip(edges[::2], edges[1::2]):
                    piece = R[lo:hi]
                    # of a line seen a second time only a stretch that runs on beyond an end of the kept line stays
                    on = ((at[lo:hi] == 0) | (at[lo:hi] == len(Q) - 1)).mean() >= 0.8
                    if path_length(piece) >= NETWORK_MIN_A * a and (on or not again):
                        nxt.append(dict(ln, P=piece, trimmed=True, also=[], closed=False,
                                        traced_length=path_length(piece) if ln['traced'] else 0.0))
                absorbed.append(dict(ids=ln['ids'], into=kept['ids'], cover=round(float(close.mean()), 2),
                                     **({} if again else {'trimmed': True})))
            cand = nxt
        lines += cand
    for uid, ln in enumerate(lines):
        ln['uids'] = [uid]

    def link(lines):
        # nodes: ends within node_r of each other (single linkage)
        def ends():
            return [(k, w, ln['P'][0 if w == 0 else -1]) for k, ln in enumerate(lines) for w in (0, 1)
                    if 'resolved_of' not in ln and not ln.get('closed')]
        def cluster(E, radius):
            parent = list(range(len(E)))
            def root(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x
            for i in range(len(E)):
                for j in range(i + 1, len(E)):
                    if E[i][0] != E[j][0] and np.linalg.norm(E[i][2] - E[j][2]) <= radius:
                        parent[root(i)] = root(j)
            groups = {}
            for i in range(len(E)):
                groups.setdefault(root(i), []).append(i)
            return [g for g in groups.values() if len(g) > 1]
        merged = True
        while merged:                                         # two ends of one vector in continuing sense: one line
            merged = False
            E = ends()
            for g in cluster(E, node_r):
                if len(g) != 2:
                    continue
                (k1, w1, p1), (k2, w2, p2) = E[g[0]], E[g[1]]
                l1, l2 = lines[k1], lines[k2]
                flip = w1 == w2
                if np.linalg.norm(l1['b'] - (-l2['b'] if flip else l2['b'])) > 0.2:
                    continue
                A = l1['P'] if w1 == 1 else l1['P'][::-1]     # A runs into the node
                B = l2['P'] if w2 == 0 else l2['P'][::-1]     # B runs out of it
                mid = (A[-1] + B[0]) / 2.0
                P = np.vstack([A[:-1], mid, B[1:]])
                b = l1['b'] if w1 == 1 else -l1['b']
                new = dict(ids=l1['ids'] + l2['ids'], family=l1['family'], b=b, P=P, bond=l1['bond'] and l2['bond'],
                           measured_length=l1['measured_length'] + l2['measured_length'], also=l1['also'] + l2['also'],
                           traced=l1['traced'] and l2['traced'], traced_length=l1['traced_length'] + l2['traced_length'],
                           uids=l1['uids'] + l2['uids'], trimmed=bool(l1.get('trimmed') or l2.get('trimmed')), closed=False)
                lines = [ln for n, ln in enumerate(lines) if n not in (k1, k2)] + [new]
                merged = True
                break
        # a c/2+p or c/2 line beside a c+p line is that line resolved into its two partials: detail, not a line of its own
        names = [vector_name(ln['b'], a, c) for ln in lines] if c else []
        whole = [k for k, name in enumerate(names) if name in RESOLVED_PAIRS or (name in FIELD_PAIRS and lines[k]['bond'])]

        ringed = {k for k, ln in enumerate(lines) if ln.get('closed')}   # lines without ends (and, later, closed across a gap)

        def beside(k, share=NETWORK_COVER):
            """The pair line (c+p, or a FIELD_PAIRS line by circuits) that line k runs beside as one of its two
            partials, as the lines stand; None when there is none. For a field track a circuit line measured in
            pieces is one line: the share of the track is taken beside all the pieces together, and the track is
            filed under the piece it lies beside most."""
            ln = lines[k]
            if not whole or k in whole:
                return None
            R = None
            best = (0.0, None)                                     # a c+p line: each piece by itself
            most = (0.0, None)                                     # a circuit line beside a field track: its pieces together
            covered = inner = ahead = behind = None
            for j in whole:
                # the two partials of a c+p line; of the other pair vectors (which the circuits read where two lines
                # are closer than a mesh cell) only what the field scan reads beside the circuit line
                pieces = names[j] not in RESOLVED_PAIRS
                pair = FIELD_PAIRS.get(names[j]) if pieces and not ln['bond'] else RESOLVED_PAIRS.get(names[j])
                other = (pair or {}).get(names[k])
                if other is None or not any(vector_name(lines[j]['b'] - sign * ln['b'], a, c) == other for sign in (1, -1)):
                    continue
                if R is None:
                    R = _resample(ln['P'], ds)
                    T = np.gradient(R, axis=0) if len(R) > 2 else np.tile(R[-1] - R[0], (len(R), 1))
                    T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
                W = _resample(lines[j]['P'], ds)
                V = W[None, :, :] - R[:, None, :]
                D = np.sqrt((V ** 2).sum(-1))
                near_j = D < NETWORK_PAIR_A * a
                close = near_j.any(axis=1)
                if not close.any():
                    continue
                # beside the pair line, not running on from its end: its nearest point of that line is more than
                # NETWORK_NODE_A from either end of it (a ring has no end)
                arc = _arc(W)
                at = arc[D.argmin(axis=1)]
                within = close if j in ringed else close & (at > node_r) & (at < arc[-1] - node_r)
                if not pieces:
                    if within[close].mean() >= 0.5 and float(close.mean()) > best[0]:
                        best = (float(close.mean()), j)
                    continue
                # ... or that end is followed by another piece of the line: the pieces lie within reach of the
                # point both further on and further back along the track, by NETWORK_NODE_A or more
                along = (V * T[:, None, :]).sum(-1)
                fore, back = (near_j & (along > node_r)).any(axis=1), (near_j & (along < -node_r)).any(axis=1)
                covered = close if covered is None else covered | close
                inner = within if inner is None else inner | within
                ahead = fore if ahead is None else ahead | fore
                behind = back if behind is None else behind | back
                if float(close.mean()) > most[0]:
                    most = (float(close.mean()), j)
            if most[1] is not None and (inner | (ahead & behind)).sum() >= 0.5 * covered.sum() and covered.mean() > best[0]:
                best = (float(covered.mean()), most[1])
            return best[1] if best[0] >= share else None
        for k in range(len(lines)):
            j = beside(k)
            if j is not None:
                lines[k]['resolved_of'] = j
        E = ends()
        nodes, at_node = [], {}
        for g in cluster(E, node_r):
            point = np.mean([E[i][2] for i in g], axis=0)
            for i in g:
                k, w, _ = E[i]
                lines[k]['P'][0 if w == 0 else -1] = point
                at_node[(k, w)] = len(nodes)
            nodes.append(dict(point=point, ends=[(E[i][0], E[i][1]) for i in g], kind='measured'))
        # what is left open is joined where the Burgers vectors allow it, nearest first (step 6 of the module text)
        def into(k, w):
            return lines[k]['b'] if w == 1 else -lines[k]['b']

        def tip(e):
            return lines[e[0]]['P'][0 if e[1] == 0 else -1]

        def left_over(n):
            return sum((into(k, w) for k, w in nodes[n]['ends']), np.zeros(3)) + nodes[n].get('extra', np.zeros(3))

        reach = {}                                                 # (line, end) -> the node it joins across a gap

        def meet(x, y, d):
            nodes.append(dict(point=(x[2] + y[2]) / 2.0, ends=[x[1], y[1]], kind='bridged', gap=round(d, 2)))
            for item in (x, y):
                at_node[item[1]] = reach[item[1]] = len(nodes) - 1

        def absorb(dst, src, d):                                   # the ends that met at `src` join node `dst`
            for e in nodes[src]['ends']:
                at_node[e] = reach[e] = dst
                nodes[dst]['ends'].append(e)
            if nodes[dst]['kind'] == 'bridged':                    # two gaps side by side: one junction
                nodes[dst]['point'] = np.mean([tip(e) for e in nodes[dst]['ends']], axis=0)
                nodes[dst]['gap'] = round(max(float(np.linalg.norm(tip(e) - tip(f))) for e in nodes[dst]['ends']
                                              for f in nodes[dst]['ends']), 2)
            else:
                nodes[dst]['joined'] = nodes[dst].get('joined', 0) + len(nodes[src]['ends'])
            nodes[src] = dict(point=nodes[src]['point'], ends=[], kind='dead')

        def own_ring(k, d):
            # a line whose own two ends stand a gap apart is a ring measured all but there: its ends cancel, and
            # it is at least NETWORK_RING times as long as the gap (a ring that lacks a quarter or less)
            return path_length(lines[k]['P']) >= max(NETWORK_RING * d, NETWORK_STUB_A * a) and (
                d <= NETWORK_GAP_A * a or seen_across((k, 0), (k, 1)))

        seen = {}

        def seen_across(e, f):
            # two free ends whose vectors cancel, with a field track that is the detail of one of their lines (step
            # 4b) running from one to the other: the field measures the line across the gap where the circuits do not
            if (e, f) not in seen:
                pe, pf = tip(e), tip(f)
                found = bool(np.linalg.norm(into(*e) + into(*f)) < 0.2)
                if found:
                    found = False
                    for ln in lines:
                        if ln.get('resolved_of') not in (e[0], f[0]):
                            continue
                        T = _resample(ln['P'], ds)
                        de, df = np.linalg.norm(T - pe, axis=1), np.linalg.norm(T - pf, axis=1)
                        along = abs(float(_arc(T)[de.argmin()] - _arc(T)[df.argmin()]))
                        if max(de.min(), df.min()) <= NETWORK_PAIR_A * a and along >= 0.5 * np.linalg.norm(pe - pf):
                            found = True
                            break
                seen[e, f] = seen[f, e] = found
            return seen[e, f]

        links = []
        while True:
            items = [('end', (k, w), p, into(k, w)) for k, w, p in E if (k, w) not in at_node]
            # a path shorter than NETWORK_STUB_A that meets nothing at either end joins only where the vectors cancel
            stub = {(k, w) for _, (k, w), _, _ in items
                    if path_length(lines[k]['P']) < NETWORK_STUB_A * a and (k, 1 - w) not in at_node}
            items += [('node', n, np.asarray(nd['point'], float), left_over(n)) for n, nd in enumerate(nodes)
                      if nd['kind'] != 'dead' and np.linalg.norm(left_over(n)) > 0.2]
            pairs = sorted(((float(np.linalg.norm(x[2] - y[2])), i, j) for i, x in enumerate(items)
                            for j, y in enumerate(items)
                            if i < j and not (x[0] == y[0] == 'end' and x[1][0] == y[1][0]
                                              and not own_ring(x[1][0], float(np.linalg.norm(x[2] - y[2]))))),
                           key=lambda t: t[0])
            # when all that is left open in the cluster is two or three items that add up to nothing, the reach is
            # NETWORK_LAST_A: the line that closes the cluster is required by what the other lines carry
            # (a line that meets nothing at either end is closed in itself, its two ends cancel: it is not one of
            # the items the others have to close on, and the longer reach is not for it)
            lone = {i for i, it in enumerate(items) if it[0] == 'end' and (it[1][0], 1 - it[1][1]) not in at_node}
            rest = [it for i, it in enumerate(items) if i not in lone]
            last = 2 <= len(rest) <= NETWORK_LAST_ITEMS and np.linalg.norm(sum((it[3] for it in rest), np.zeros(3))) < 0.2
            reach_a = (NETWORK_LAST_A if last else NETWORK_REACH_A) * a
            far = [t for t in pairs if NETWORK_GAP_A * a < t[0] and (
                       t[0] <= (NETWORK_REACH_A * a if (t[1] in lone or t[2] in lone) else reach_a)
                       or (items[t[1]][0] == items[t[2]][0] == 'end' and seen_across(items[t[1]][1], items[t[2]][1])))]
            # a line that no measurement gives (two junctions, nothing between) comes after every measured end
            # (of a line, not of a stub) that closes a junction within the same reach
            far.sort(key=lambda t: (items[t[1]][0] == items[t[2]][0] == 'node'
                                    or any(it[0] == 'end' and it[1] in stub for it in (items[t[1]], items[t[2]])), t[0]))
            pairs = [t for t in pairs if t[0] <= NETWORK_GAP_A * a]
            done = False
            near_pairs = list(pairs)
            for stage, (d, i, j) in ([(0, t) for t in pairs] + [(1, (0.0, -1, -1))] + [(2, t) for t in far]
                                     + [(3, t) for t in near_pairs + far]):
                if stage == 1:                                     # (b) two free ends, one named vector left over
                    for d, i, j in pairs:
                        x, y = items[i], items[j]
                        if x[0] != 'end' or y[0] != 'end' or (c and vector_name(x[3] + y[3], a, c) not in NETWORK_BRIDGE_ARMS):
                            continue
                        if x[1] in stub or y[1] in stub:
                            continue
                        meet(x, y, d)
                        done = True
                        break
                    if done:
                        break
                    continue
                x, y = items[i], items[j]                          # (a) the left-over vectors cancel
                if x[0] == 'node' and y[0] == 'end':
                    x, y = y, x
                if x[0] == 'end' and y[0] == 'node' and at_node.get((x[1][0], 1 - x[1][1])) == y[1] \
                        and path_length(lines[x[1][0]]['P']) < NETWORK_RING * d:
                    continue                                       # a line does not turn back to the junction it left
                if stage == 3:                                     # (c) a free end and a node or another free end,
                    spot = y[2] if y[0] == 'node' else (x[2] + y[2]) / 2.0   # where the two will stand
                    if x[1] in stub or (y[0] == 'end' and y[1] in stub):
                        continue
                    if x[0] != 'end' or not any(                   # with a third open item within reach that cancels
                            z is not x and z is not y and np.linalg.norm(x[3] + y[3] + z[3]) < 0.2
                            and np.linalg.norm(z[2] - spot) <= reach_a for z in items):
                        continue
                elif np.linalg.norm(x[3] + y[3]) > 0.2:
                    continue
                if y[0] == 'end':                                  # two free ends: the line continues across the gap
                    meet(x, y, d)
                elif x[0] == 'end':                                # a free end reaches a node
                    at_node[x[1]] = reach[x[1]] = y[1]
                    nodes[y[1]]['ends'].append(x[1])
                    nodes[y[1]]['joined'] = nodes[y[1]].get('joined', 0) + 1
                elif nodes[x[1]]['kind'] == nodes[y[1]]['kind'] == 'measured' or d > NETWORK_GAP_A * a:
                    # two nodes where measured ends meet, or two nodes further apart than a gap: the line between
                    # them that was not measured
                    links.append(dict(b=np.array(x[3], float), nodes=(x[1], y[1])))
                    nodes[x[1]]['extra'] = nodes[x[1]].get('extra', np.zeros(3)) - x[3]
                    nodes[y[1]]['extra'] = nodes[y[1]].get('extra', np.zeros(3)) + x[3]
                else:                                              # ends met across a gap: which pairs off with which
                    dst, src = (x[1], y[1]) if nodes[x[1]]['kind'] == 'measured' else (y[1], x[1])   # is not measured
                    if nodes[src]['kind'] == 'measured':
                        dst, src = src, dst
                    absorb(dst, src, d)
                done = True
                break
            if not done:
                break
        alive = [n for n, nd in enumerate(nodes) if nd['kind'] != 'dead']
        number = {n: m for m, n in enumerate(alive)}
        ringed |= {k for k in range(len(lines)) if at_node.get((k, 0)) is not None and at_node.get((k, 0)) == at_node.get((k, 1))
                   and len(nodes[at_node[(k, 0)]]['ends']) == 2}
        # traced paths that connect to no measured line (through nodes, required lines or the c+p line they resolve)
        group = list(range(len(lines)))

        def root(x):
            while group[x] != x:
                group[x] = group[group[x]]
                x = group[x]
            return x
        for n in alive:
            ks = [k for k, _ in nodes[n]['ends']]
            for k in ks[1:]:
                group[root(k)] = root(ks[0])
        for lk in links:
            ks = [nodes[n]['ends'][0][0] for n in lk['nodes'] if nodes[n]['ends']]
            for k in ks[1:]:
                group[root(k)] = root(ks[0])
        for k, ln in enumerate(lines):
            if 'resolved_of' in ln:
                group[root(k)] = root(ln['resolved_of'])
        held = {root(k) for k, ln in enumerate(lines) if not ln['traced']}
        apart = {}                                         # traced paths that join no measured line, by their group
        for k, ln in enumerate(lines):
            if ln['traced'] and root(k) not in held:
                apart.setdefault(root(k), []).append(k)
        loose = set()
        for ks in apart.values():
            # such a group stays where it is a line: at least NETWORK_STUB_A long in all, or closed on itself
            if sum(path_length(lines[k]['P']) for k in ks) >= NETWORK_STUB_A * a or any(lines[k].get('closed') for k in ks):
                for k in ks:
                    lines[k]['unconnected'] = True
            else:
                loose |= {u for k in ks for u in lines[k]['uids']}
        if loose:
            return None, loose
        # every line once more as one smooth curve that ends on its nodes; what lies beyond its last station is inferred
        for k, ln in enumerate(lines):
            if 'resolved_of' in ln:
                continue
            ln['inferred_length'] = float(sum(np.linalg.norm(tip(e) - nodes[n]['point']) for e, n in reach.items() if e[0] == k))
            if ln.get('closed'):                                   # a ring has no node to be led onto
                continue
            pins = [np.asarray(nodes[at_node[(k, w)]]['point'], float) if (k, w) in at_node else None for w in (0, 1)]
            ln['P'] = fit_line(ln['P'], hop / 2.0, pins[0], pins[1])
        # a c/2 or c/2+p line that joined nothing and lies beside a c+p line as completed, over at least half of
        # its length (the stretch of the c+p line it lies beside was joined across a gap, so its course there is
        # not measured), is that line resolved into its two partials there
        for k, ln in enumerate(lines):
            if 'resolved_of' not in ln and (k, 0) not in at_node and (k, 1) not in at_node and not ln.get('closed'):
                j = beside(k, 0.5)
                if j is not None:
                    ln['resolved_of'] = j
        # a resolved partial closes onto its c+p line at both ends, as far along it as it stands off
        for k, ln in enumerate(lines):
            if 'resolved_of' not in ln or ln.get('closed'):
                continue
            W = _resample(lines[ln['resolved_of']]['P'], ds)
            s = _arc(W)
            at, off = [], []
            for p in (ln['P'][0], ln['P'][-1]):
                d = np.linalg.norm(W - p, axis=1)
                at.append(float(s[int(d.argmin())]))
                off.append(float(d.min()))
            sign = 1.0 if at[1] >= at[0] else -1.0
            pins = [np.array([np.interp(np.clip(t, 0.0, s[-1]), s, W[:, m]) for m in range(3)])
                    for t in (at[0] - sign * off[0], at[1] + sign * off[1])]
            ln['inferred_length'] = float(np.linalg.norm(pins[0] - ln['P'][0]) + np.linalg.norm(pins[1] - ln['P'][-1]))
            ln['P'] = fit_line(ln['P'], hop / 2.0, pins[0], pins[1])
        # A path shorter than NETWORK_STUB_A that stands on one junction, ends free within a gap's reach of that
        # same junction, and without which the junction conserves the Burgers vector, is not a line that leaves
        # the junction: a turn of the core inside it. A fragment, as rule 8 has it. (Full set at the 20 a detour,
        # 2 nm mixed c at 3 ps: a p path of 5.5 A whose free end lies 1.1 a from the junction of three p lines it
        # starts at; the three conserve at both of their junctions without it.)
        for k, ln in enumerate(lines):
            if 'resolved_of' in ln or ln.get('closed') or path_length(ln['P']) >= NETWORK_STUB_A * a:
                continue
            held = [w for w in (0, 1) if (k, w) in at_node]
            if len(held) != 1:
                continue
            w, n = held[0], at_node[(k, held[0])]
            free = ln['P'][-1 if w == 0 else 0]
            if (len(nodes[n]['ends']) >= 3 and np.linalg.norm(free - np.asarray(nodes[n]['point'], float)) <= NETWORK_GAP_A * a
                    and np.linalg.norm(left_over(n) - into(k, w)) <= 0.05 * a):
                nodes[n]['ends'].remove((k, w))
                del at_node[(k, w)]
                reach.pop((k, w), None)
        out_lines = []
        for k, ln in enumerate(lines):
            P = _resample(ln['P'], NETWORK_DRAW_A * a)             # the viewer draws a spline through these
            inferred = []                                          # the stretch across a gap is part of the fitted line
            causes = [None, None]
            if 'resolved_of' not in ln and not ln.get('closed'):
                for w in (0, 1):
                    if (k, w) in at_node:
                        continue
                    here = ln['P'][0 if w == 0 else -1]
                    near_ends = [(float(np.linalg.norm(q - here)), why) for q, why, circ in raw_ends if circ == bool(ln['bond'])]
                    d, why = min(near_ends, key=lambda x: x[0]) if near_ends else (np.inf, None)
                    # an end made by trimming (the path runs on beside a line it repeats) is no end of a measurement
                    causes[w] = why if d <= node_r else 'beside the line it repeats' if ln.get('trimmed') else None
            out_lines.append(dict(index=k, line_ids=ln['ids'], also=ln['also'], burgers_type=ln['family'],
                                  burgers_vector=ln['b'].tolist(), points=P.tolist(), length=path_length(ln['P']),
                                  measured_length=ln['measured_length'], bond_circuits=bool(ln['bond']),
                                  traced_length=float(min(ln.get('traced_length', 0.0), path_length(ln['P']))),
                                  trimmed=bool(ln.get('trimmed')),
                                  ends=[number.get(at_node.get((k, 0))), number.get(at_node.get((k, 1)))],
                                  end_causes=causes, **({'unconnected': True} if ln.get('unconnected') else {}),
                                  **({'closed': True} if ln.get('closed') else {}),
                                  **({'resolved_of': ln['resolved_of']} if 'resolved_of' in ln else {}),
                                  **({'fragment': True} if 'resolved_of' not in ln and (k, 0) not in at_node
                                     and (k, 1) not in at_node and path_length(ln['P']) < NETWORK_STUB_A * a else {}),
                                  inferred=inferred, inferred_length=float(ln.get('inferred_length', 0.0))))
        out_nodes = []
        for n in alive:
            nd, total = nodes[n], left_over(n)
            out_nodes.append(dict(index=number[n], point=np.asarray(nd['point']).tolist(), kind=nd['kind'], lines=[k for k, _ in nd['ends']],
                                  residual=total.tolist(), residual_A=float(np.linalg.norm(total)),
                                  **({'residual_type': vector_name(total, a, c)} if c else {}),
                                  **({'gap': nd['gap']} if 'gap' in nd else {}),
                                  **({'joined': nd['joined']} if 'joined' in nd else {})))
        out_links = []
        for n, lk in enumerate(links):
            P = np.array([nodes[lk['nodes'][0]]['point'], nodes[lk['nodes'][1]]['point']], float)
            name = vector_name(lk['b'], a, c) if c else 'link'
            out_links.append(dict(index=n, nodes=[number[m] for m in lk['nodes']], burgers_vector=lk['b'].tolist(),
                                  points=P.tolist(), length=path_length(P), name=name,
                                  burgers_type=FAMILY_TYPE.get(name, name)))
        length, inferred_length, resolved_length, fragment_length, traced_length = {}, {}, {}, {}, {}
        for ln in out_lines:
            if ln.get('fragment'):
                fragment_length[ln['burgers_type']] = fragment_length.get(ln['burgers_type'], 0.0) + ln['length']
                continue
            if 'resolved_of' in ln:                                # its measured part; the closing stretches are inferred
                resolved_length[ln['burgers_type']] = (resolved_length.get(ln['burgers_type'], 0.0)
                                                       + max(ln['length'] - ln['inferred_length'], 0.0))
                continue
            length[ln['burgers_type']] = length.get(ln['burgers_type'], 0.0) + ln['length']
            if ln['traced_length']:
                traced_length[ln['burgers_type']] = traced_length.get(ln['burgers_type'], 0.0) + ln['traced_length']
            if ln['inferred_length']:
                inferred_length[ln['burgers_type']] = inferred_length.get(ln['burgers_type'], 0.0) + ln['inferred_length']
        for lk in out_links:                                       # a line two nodes require: inferred over its whole length
            length[lk['burgers_type']] = length.get(lk['burgers_type'], 0.0) + lk['length']
            inferred_length[lk['burgers_type']] = inferred_length.get(lk['burgers_type'], 0.0) + lk['length']
        return dict(version=VERSION, lines=out_lines, nodes=out_nodes, links=out_links, length=length,
                    inferred_length=inferred_length, resolved_length=resolved_length, fragment_length=fragment_length,
                    traced_length=traced_length, absorbed=absorbed,
                    free_ends=sum(e is None for ln in out_lines if 'resolved_of' not in ln and not ln.get('fragment')
                                  and not ln.get('closed') for e in ln['ends']),
                    free_end_causes=_count([why or 'not known' for ln in out_lines if 'resolved_of' not in ln
                                            and not ln.get('fragment') and not ln.get('closed')
                                            for e, why in zip(ln['ends'], ln['end_causes']) if e is None]),
                    parameters=dict(hop_A=hop, near_A=near, node_A=node_r, gap_A=NETWORK_GAP_A * a,
                                    reach_A=NETWORK_REACH_A * a,
                                    stub_A=NETWORK_STUB_A * a, pair_A=NETWORK_PAIR_A * a)), set()

    # step 9: a traced path is part of the network only where it connects to a measured line; the others are left out
    left_out = []
    while True:
        net, loose = link([dict(ln, P=ln['P'].copy(), ids=list(ln['ids']), also=list(ln['also'])) for ln in lines])
        if not loose:
            break
        left_out += [dict(ids=ln['ids'], burgers_type=ln['family'], length=path_length(ln['P'])) for ln in lines
                     if ln['uids'][0] in loose]
        lines = [ln for ln in lines if ln['uids'][0] not in loose]
    net['left_out'] = left_out
    return net


def record_box(cascade: Dict):
    """The three edge lengths of the periodic box of a record (orthogonal), or None where it has none."""
    try:
        box = np.asarray(cascade.get('box') if cascade.get('box') is not None else cascade.get('boxSize'), float).reshape(-1)[:3]
    except (TypeError, ValueError):
        return None
    return box if box.shape == (3,) and bool(np.all(box > 0)) else None


def nearest_image(points, placed, box):
    """`points` moved as one body by whole box lengths to where they come nearest to `placed`:
    (moved points, shift, distance)."""
    P = np.asarray(points, float).reshape(-1, 3)
    Q = np.asarray(placed, float).reshape(-1, 3)
    if box is None or not len(P) or not len(Q):
        return P, np.zeros(3), float('inf') if not len(P) or not len(Q) else float(_distance(P, Q).min())
    d = P[:, None, :] - Q[None, :, :]
    d -= box * np.round(d / box)
    n = np.sqrt((d ** 2).sum(-1))
    i, j = np.unravel_index(int(np.argmin(n)), n.shape)
    shift = -box * np.round((P[i] - Q[j]) / box)
    return P + shift, shift, float(n[i, j])


def one_image(branches: List[Dict], box) -> List[Dict]:
    """The measured paths of a record brought into one periodic image, path by path: the longest stays, then each
    time the path that comes nearest to those already placed is moved by whole box lengths to where it is nearest
    (`image_shift`). The paths of a loop that lies across the box boundary come from the field in different
    images, and ends that meet through the boundary were left free (full set, the a loops placed on a corner, an
    edge and a face of the box: 100 free ends in 30 states, each loop one ring)."""
    if box is None or len(branches) < 2:
        return branches
    full = [np.asarray(br.get('points', []), float).reshape(-1, 3) for br in branches]
    thin = [P[np.unique(np.linspace(0, len(P) - 1, min(len(P), 48)).astype(int))] if len(P) else P for P in full]
    todo = [k for k in range(len(full)) if len(full[k])]
    if len(todo) < 2:
        return branches
    first = max(todo, key=lambda k: len(full[k]))
    shifts = {first: np.zeros(3)}
    best = {k: nearest_image(thin[k], thin[first], box)[1:] for k in todo if k != first}
    while best:
        k = min(best, key=lambda j: best[j][1])
        shifts[k] = best.pop(k)[0]
        new = thin[k] + shifts[k]
        for j in best:
            shift, d = nearest_image(thin[j], new, box)[1:]
            if d < best[j][1]:
                best[j] = (shift, d)
    return [br if k not in shifts or not np.any(shifts[k]) else
            dict(br, points=(full[k] + shifts[k]).tolist(), image_shift=shifts[k].tolist())
            for k, br in enumerate(branches)]


def contour_in_image(points, near, box):
    """A closed contour as one unbroken polyline (each point in the image nearest the one before it), moved to the
    periodic image nearest the points `near`."""
    P = np.asarray(points, float).reshape(-1, 3).copy()
    if box is None or len(P) < 2:
        return P
    steps = np.diff(P, axis=0)
    steps -= box * np.round(steps / box)
    P = np.vstack([P[:1], P[0] + np.cumsum(steps, axis=0)])
    return nearest_image(P, near, box)[0]


def beside_contour(line_points, contour_points, a: float, box=None) -> float:
    """The share of a line lying within NETWORK_RIM_A of a contour (a closed polyline). A whole a line traced by
    circuits beside the contour of an a loop over NETWORK_COVER of its length is that loop's rim seen a second
    time: measured on the 3 nm c+a at 5 ps, 87% of such a line lies within 1.5 a of the contour (median 1.7 A)."""
    P = np.asarray(contour_points, float).reshape(-1, 3)
    Q = np.asarray(line_points, float).reshape(-1, 3)
    if len(P) < 2 or len(Q) < 2:
        return 0.0
    P = contour_in_image(P, Q, box)
    if np.linalg.norm(P[0] - P[-1]) > 1e-6:
        P = np.vstack([P, P[:1]])
    ds = NETWORK_NEAR_A * a / 3.0
    return float((_distance(_resample(Q, ds), _resample(P, ds)) < NETWORK_RIM_A * a).mean())


def contour_beside(contour_points, paths, a: float, box=None) -> float:
    """The share of a contour (a closed polyline) lying within NETWORK_RIM_A of any of the lines `paths`."""
    P = np.asarray(contour_points, float).reshape(-1, 3)
    paths = [np.asarray(q, float).reshape(-1, 3) for q in paths if len(q) >= 2]
    if len(P) < 2 or not paths:
        return 0.0
    P = contour_in_image(P, np.vstack(paths), box)
    if np.linalg.norm(P[0] - P[-1]) > 1e-6:
        P = np.vstack([P, P[:1]])
    ds = NETWORK_NEAR_A * a / 3.0
    return float((_distance(_resample(P, ds), np.vstack([_resample(q, ds) for q in paths])) < NETWORK_RIM_A * a).mean())


def parent_rim(points, net: Dict, a: float, box=None) -> Dict:
    """The rim of a loop read c or c+a against the measured lines of its cluster. `covered`: the share of the rim
    with a line that has a c component within NETWORK_PAIR_A (there the loop is in partials); `stretches`: the
    rest, the loop's own line, each stretch at least NETWORK_STUB_A long; `length`: their sum."""
    P = np.asarray(points, float).reshape(-1, 3)
    out = dict(covered=0.0, rim_length=path_length(P), length=path_length(P), stretches=[])
    paths = []
    for ln in list(net.get('lines', [])) + list(net.get('links', [])):
        if abs(ln['burgers_vector'][2]) < 0.2:
            continue
        paths.append(np.asarray(ln['points'], float))
        paths += [np.asarray(seg, float) for seg in ln.get('inferred', [])]
    if len(P) >= 3 and paths:
        P = contour_in_image(P, np.vstack(paths), box)
        out.update(rim_length=path_length(P), length=path_length(P))
    if len(P) < 3 or not paths:
        if len(P) >= 2:
            out['stretches'] = [dict(points=P.tolist(), length=path_length(P))]
        return out
    ds = NETWORK_NEAR_A * a / 3.0
    closed = bool(np.linalg.norm(P[0] - P[-1]) < 1e-6)
    R = _resample(P, ds)
    Q = np.vstack([_resample(q, ds) for q in paths])
    near = _distance(R, Q) < NETWORK_PAIR_A * a
    step = path_length(P) / max(len(R) - 1, 1)
    n = len(R) - 1 if closed else len(R)                      # a closed rim: the last point is the first
    near = near[:n]
    if near.all() or not near.any():
        out.update(covered=float(near.all()), length=0.0 if near.all() else out['rim_length'])
        if not near.any():
            out['stretches'] = [dict(points=P.tolist(), length=path_length(P))]
        return out
    start = int(np.argmax(near)) if closed else 0             # start on a covered point, so no run wraps round
    order = [(start + i) % n for i in range(n)] if closed else list(range(n))
    runs, run = [], []
    for i in order:
        if near[i]:
            if run:
                runs.append(run)
            run = []
        else:
            run.append(i)
    if run:
        runs.append(run)
    stretches = []
    for run in runs:
        Q2 = R[run] if not closed else R[np.array(run)]
        if (len(run) - 1) * step >= NETWORK_STUB_A * a:
            stretches.append(dict(points=simplify(Q2, NETWORK_SIMPLIFY_A * a).tolist(), length=path_length(Q2)))
    own = float(sum(s['length'] for s in stretches))
    out.update(covered=float(1.0 - own / out['rim_length']) if out['rim_length'] else 0.0, length=own, stretches=stretches)
    return out


BASAL_PARTIAL = '1/3<10-10>'     # the Burgers type of a measured basal partial (p)


def measured_branches(cascade: Dict) -> List[Dict]:
    """The measured HCP partial paths of a record: those of partial mode, or the ones a perfect-dissociated
    run kept from a record that carries them (`hcp_partial_lines`, set in savi/easy.py)."""
    return ((cascade.get('hcp_partial_analysis') or cascade.get('hcp_partial_lines') or {}).get('branches')) or []


def traced_branches(cascade: Dict) -> List[Dict]:
    """The paths the circuit tracer followed without a phase witness (savi/hcp_bond_partials.py); not lines of the
    record. The network takes them in where they connect to a measured line (step 9)."""
    return ((cascade.get('hcp_partial_analysis') or cascade.get('hcp_partial_lines') or {}).get('traced_branches')) or []


def has_site_measurement(cascade):
    """Recognise a site record even when a conversion lost the outer version tag."""
    if cascade.get('hcp_direct') in ('HD-008.1', 'HD-009.1', 'HD-010.1', 'HD-015.1'):
        return True
    return any(isinstance(cascade.get(k), dict)
               and cascade[k].get('source') == 'ideal_site_displacement'
               for k in ('hcp_partial_analysis', 'hcp_partial_lines'))


def _expects_fit(cascade):
    return ('hcp_direct' in cascade or has_site_measurement(cascade)
            or os.environ.get('SAVI_HCP_PARTIAL_DRAW') in ('direct', 'sites'))


def _fit_module(cascade):
    """Explicit read modes must validate their own record type."""
    mode = os.environ.get('SAVI_HCP_PARTIAL_DRAW')
    if mode == 'sites' or (mode != 'direct' and has_site_measurement(cascade)):
        from . import hcp_site_network
        return hcp_site_network
    from . import hcp_direct_field
    return hcp_direct_field


def network_drawing(cascade: Dict) -> bool:
    """Whether the measured HCP partial lines of this record are exported as their linked network (HD-005)
    instead of placed per rim cell (hcp_partial_rims). Opt-in while under review: SAVI_HCP_PARTIAL_DRAW=network."""
    if (str(cascade.get('structure', '')).lower() == 'hcp'
            and _expects_fit(cascade)):
        _fit_module(cascade).validate(cascade)
        return True  # No legacy rim placement, even on abstention.
    return (os.environ.get('SAVI_HCP_PARTIAL_DRAW') == 'network' and str(cascade.get('structure', '')).lower() == 'hcp'
            and bool(measured_branches(cascade) or traced_branches(cascade)))


def counts_basal(cascade: Dict) -> bool:
    """Partial mode counts every measured partial line. Perfect-dissociated counts the lines out of the basal
    plane and draws the basal partials (p), which bound the basal faults linking them, without counting them;
    so does strict perfect where it reports lines (a strict record that kept them, `strict_reports_lines`)."""
    return cascade.get('hcp_perfect_mode') != 'dissociated' and not strict_reports_lines(cascade)


def keeps_lines(cascade: Dict) -> bool:
    """Whether a perfect-mode run keeps the measured partial lines of its record (savi/easy.py): perfect-dissociated
    always; strict perfect only with the drawing switch."""
    mode = cascade.get('hcp_perfect_mode')
    return mode == 'dissociated' or (mode == 'strict' and os.environ.get('SAVI_HCP_PARTIAL_DRAW') == 'network')


def strict_reports_lines(cascade: Dict) -> bool:
    """A strict-perfect record that kept the measured lines of its partial record. Strict perfect reports a loop
    read in pieces as its parent loop; where no parent is named for a cluster it reports what perfect-dissociated
    reports there, the measured lines where they are the report of the cluster, and nothing is drawn of the
    lines of any other cluster (full set, 5 nm c at three thermal states: the contours read c over 83 to 94 A of
    a rim the circuits follow all the way round, 155 to 159 A)."""
    return bool(cascade.get('hcp_perfect_mode') == 'strict' and cascade.get('hcp_partial_lines')
                and not cascade.get('hcp_partial_analysis'))


def group_branches(branches: List[Dict], a: float, with_loops=None) -> Dict:
    """The measured paths by cluster: {cluster id (str): [branch, ...]}. A path is filed under the cluster its
    stations lie nearest to, which for a line at the edge of a loop can be a small neighbouring cluster (a few
    vacancies beside the loop). Such a group, of a cluster without a contour of its own (`with_loops`: the ids of
    the clusters that have one; None: no group is moved), joins the group it comes within NETWORK_GAP_A of."""
    groups = {}
    for br in branches:
        if br.get('closed') is not False and br.get('method') != 'reciprocal_bond_circuits':
            continue
        P = np.asarray(br.get('points', []), float)
        if P.ndim != 2 or P.shape[1:] != (3,) or len(P) < 2:
            continue
        groups.setdefault(str(br.get('cluster_id')), []).append(br)
    if with_loops is None or len(groups) < 2:
        return groups
    hosts = {cid for cid in groups if cid in with_loops}
    points = {cid: np.concatenate([np.asarray(br['points'], float) for br in group]) for cid, group in groups.items()}
    for cid in [cid for cid in groups if cid not in hosts]:
        best = None
        for host in hosts:
            d = min(_distance(np.asarray(br['points'], float), points[host]).min() for br in groups[cid])
            if d <= NETWORK_GAP_A * a and (best is None or d < best[0]):
                best = (d, host)
        if best is not None:
            groups[best[1]].extend(dict(br, filed_under=cid) for br in groups.pop(cid))
    return groups


def refile_by_contour(groups: Dict, loops: Dict, a: float, box=None) -> Dict:
    """Every path under the cluster whose contour it lies nearest to. The circuit tracer files a path under the
    cluster whose atom window it was found in, and the windows of two loops closer than a window margin overlap:
    each holds a stretch of the other's line, or all of it, and the stretch was a line of both clusters (full
    set, a c loop 30 A from an a loop: 19 A of the c/2+p line and 18 A of the a line counted twice; two a loops
    25 A apart: every line of each in the network of the other). Filed under its own cluster, the same line
    measured twice is counted once (step 3). A path moves only where another cluster's contour is nearer than
    its own cluster's by NETWORK_NEAR_A; a cluster without a contour keeps its paths."""
    rims = {}
    for cid, cluster_loops in (loops or {}).items():
        P = [np.asarray(lp.get('points', []), float).reshape(-1, 3) for lp in cluster_loops or [] if isinstance(lp, dict)]
        P = [x for x in P if len(x) >= 2]
        if P:
            rims[str(cid)] = P
    if len(rims) < 2 or not any(cid in rims for cid in groups):
        return groups
    near = NETWORK_NEAR_A * a

    def off(points, cid):                     # mean distance of the path to the contours of a cluster
        return min(float(_distance(points, _resample(np.vstack([Q, Q[:1]]), near)).mean())
                   for Q in (contour_in_image(R, points, box) for R in rims[cid]))
    out, moved = {cid: [] for cid in groups}, False
    for cid, group in groups.items():
        for br in group:
            home = cid
            if cid in rims:
                P = _resample(np.asarray(br['points'], float), near)
                own = off(P, cid)
                if own > near:                # a path on its own cluster's contour is at home
                    d, best = min((off(P, other), other) for other in rims if other != cid)
                    if d + near < own:
                        home = best
            if home != cid:
                moved = True
                out.setdefault(home, []).append(dict(br, filed_under=cid, seen_from_window_of=cid))
            else:
                out[cid].append(br)
    return {cid: group for cid, group in out.items() if group} if moved else groups


def cascade_partial_networks(cascade: Dict) -> Dict:
    """One network per cluster of the measured HCP partial paths of a record: {cluster id (str): network}."""
    if str(cascade.get('structure', '')).lower() != 'hcp':
        return {}
    if _expects_fit(cascade):
        return _fit_module(cascade).networks(cascade)
    branches, traced_all = measured_branches(cascade), traced_branches(cascade)
    a = cascade.get('lat_param') or cascade.get('latticeConst') or cascade.get('lattice_const')
    c = cascade.get('lat_c') or cascade.get('latticeConstC') or cascade.get('lattice_const_c')
    if not (branches or traced_all) or not a:
        return {}
    # every path into one periodic image, so that the ends of a loop across the box boundary can meet
    placed = one_image(list(branches) + list(traced_all), record_box(cascade))
    branches, traced_all = placed[:len(branches)], placed[len(branches):]
    with_loops = {str(cid) for cid, loops in (cascade.get('loops') or {}).items() if loops}
    groups = refile_by_contour(group_branches(branches, float(a), with_loops), cascade.get('loops'), float(a),
                               record_box(cascade))
    # a traced path belongs to the group whose measured paths it comes nearest, within NETWORK_GAP_A; further off
    # (or in a cluster without a measured path) it is filed under its own cluster, where it stays if it is a line
    traced = {cid: [] for cid in groups}
    points = {cid: np.concatenate([np.asarray(br['points'], float) for br in group]) for cid, group in groups.items()}
    for br in traced_all:
        P = np.asarray(br.get('points', []), float)
        if P.ndim != 2 or P.shape[1:] != (3,) or len(P) < 2:
            continue
        d, cid = min([(float(_distance(P, points[cid]).min()), cid) for cid in groups] or [(np.inf, None)])
        if d > NETWORK_GAP_A * float(a):
            cid = str(br.get('cluster_id'))
        traced.setdefault(cid, []).append(br)
    nets = {cid: build_network(groups.get(cid, []), float(a), float(c) if c else None, traced=traced[cid])
            for cid in traced}
    return {cid: net for cid, net in nets.items() if net['lines']}
