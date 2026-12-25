"""Rim line model of an HCP loop in partial mode, for display.

Partial mode measures each partial of a dissociated HCP rim station by station (signed atom-bond closure and
displacement winding). The measured path hops from atom row to atom row, so drawn as it is it wanders about
the rim. The cubic close-packed display places its partials per rim cell instead: one position per cell of the
rim, so a partial runs alongside the rim it belongs to. This module does the same for HCP.

For every measured partial of a loop:
  1. each measured station is located on the loop's rim: arc position s, offset in the loop plane (radial,
     positive outwards) and offset along the loop normal;
  2. the rim is divided into cells of one lattice spacing a; the partial's position in a cell is the median
     of its measured stations in that cell, cells without a station inside the covered stretch are
     interpolated, and the positions are averaged over three cells;
  3. the partial is drawn through those cell positions, over the stretch of rim it was measured on.
Two measured paths of the same partial type that lie within HCP_PARTIAL_MERGE_A a of each other over the cells
they share are one partial (their stations are pooled). A field-track candidate lying that close to a partial
measured by bond circuits is the same line seen by the older scan: it is recorded on that partial and not
drawn a second time.

A partial does not end in free space. As in the cubic close-packed rim model, it leaves and rejoins the line
it belongs to at the ends of its measured stretch:
  - where another partial ends within HCP_PARTIAL_NODE_A a, the ends meet at one node: on the rim where the
    rim is drawn next to them, else at their mean;
  - else, where the rim itself is drawn next to the end, the partial joins the rim at the end of its last cell;
  - else, where another placed partial passes within HCP_PARTIAL_JOIN_A a, it joins that partial;
  - else it joins the rim.
The rim cells fall into split spans (at least one partial placed) and compact runs (none). The rim is drawn
(`rim_runs`) wherever fewer than two partials are placed: with one partial only, its partner was not measured
and the pair is unresolved there, so the loop's own line stays. With two or more, the partials stand for the
rim. Beyond the joins nothing is added that was not measured: a partial is placed only in rim cells it was
measured in, and the measured stations stay in the record. Counts, loops and Burgers readings are not changed.
"""
import numpy as np

HCP_PARTIAL_RIM_CELL_A = 1.0       # rim cell, in units of a
HCP_PARTIAL_RIM_REACH_A = 4.0      # a station farther than this from the rim is not placed, in units of a
HCP_PARTIAL_MERGE_A = 0.75         # two paths of one partial type closer than this are one partial, in units of a
HCP_PARTIAL_MIN_STATIONS = 3       # fewest stations within reach for a partial to be placed
HCP_PARTIAL_MIN_CELLS = 2          # fewest rim cells a placed partial covers
HCP_PARTIAL_NODE_A = 1.5           # ends of two partials closer than this meet at one node, in units of a
HCP_PARTIAL_JOIN_A = 2.5           # an end joins another partial passing closer than this, in units of a
VERSION = 'hcp partial rims 1.1'


class Rim:
    """A closed rim polyline with arc length, a fixed normal and an outward radial direction."""

    def __init__(self, points, normal=None, box=None):
        P = np.asarray(points, float).reshape(-1, 3)
        if len(P) > 1 and np.allclose(P[0], P[-1]):
            P = P[:-1]
        self.P = P
        self.Q = np.vstack([P, P[:1]])
        self.seg = np.linalg.norm(np.diff(self.Q, axis=0), axis=1)
        self.s = np.r_[0.0, np.cumsum(self.seg)]
        self.L = float(self.s[-1])
        self.centre = P.mean(axis=0)
        if normal is None:
            normal = np.linalg.svd(P - self.centre)[2][2]
        n = np.asarray(normal, float)
        self.n = n / np.linalg.norm(n)
        self.box = None if box is None else np.asarray(box, float).reshape(-1)[:3]

    def image(self, X):
        """The periodic image of the points nearest the rim's centre."""
        X = np.asarray(X, float).reshape(-1, 3).copy()
        if self.box is not None:
            on = self.box > 0
            X[:, on] -= self.box[on] * np.round((X[:, on] - self.centre[on]) / self.box[on])
        return X

    def at(self, s):
        """Point of the rim at arc position s (any real number; the rim is closed)."""
        s = np.mod(s, self.L)
        i = min(int(np.searchsorted(self.s, s, side='right')) - 1, len(self.seg) - 1)
        t = (s - self.s[i]) / self.seg[i] if self.seg[i] > 0 else 0.0
        return self.Q[i] + t * (self.Q[i + 1] - self.Q[i])

    def radial(self, s, half):
        """Outward in-plane unit vector at s, from the chord between s - half and s + half."""
        t = self.at(s + half) - self.at(s - half)
        e = np.cross(t, self.n)
        norm = np.linalg.norm(e)
        if norm < 1e-9:
            e = self.at(s) - self.centre
            e -= (e @ self.n) * self.n
            norm = np.linalg.norm(e)
        e = e / norm
        out = self.at(s) - self.centre
        return e if e @ out >= 0 else -e

    def locate(self, p):
        """Nearest rim point to p: (arc position, distance)."""
        a, b = self.Q[:-1], self.Q[1:]
        ab = b - a
        t = np.clip(np.einsum('ij,ij->i', p - a, ab) / np.maximum(np.einsum('ij,ij->i', ab, ab), 1e-12), 0.0, 1.0)
        d = np.linalg.norm(p - (a + t[:, None] * ab), axis=1)
        i = int(np.argmin(d))
        return float(self.s[i] + t[i] * self.seg[i]), float(d[i])


def _stations(rim, points, cell, reach):
    """Stations of one measured path on the rim: unwrapped arc position, radial and normal offsets."""
    X = rim.image(points)
    rows = []
    for p in X:
        s, d = rim.locate(p)
        if d > reach:
            continue
        off = p - rim.at(s)
        rows.append((s, off @ rim.radial(s, 0.5 * cell), off @ rim.n, *p))
    if len(rows) < HCP_PARTIAL_MIN_STATIONS:
        return None
    A = np.asarray(rows, float)
    s = A[:, 0].copy()
    for i in range(1, len(s)):                      # follow the path across the seam of the closed rim
        s[i] += rim.L * np.round((s[i - 1] - s[i]) / rim.L)
    A[:, 0] = s
    return A


def _cells(rim, A, cell):
    """Per rim cell: median position and offsets of the stations, gaps interpolated, averaged over three cells.
    Returns (first cell index, radial offsets, normal offsets, stations per cell, closed, cell width,
    number of rim cells, positions)."""
    n_rim = max(int(round(rim.L / cell)), 3)
    w = rim.L / n_rim
    k = np.floor(A[:, 0] / w).astype(int)
    k0, k1 = int(k.min()), int(k.max())
    closed = k1 - k0 + 1 >= n_rim
    if closed:                                       # a partial measured all the way round: one value per rim cell
        k = np.mod(k, n_rim)
        k0, k1 = 0, n_rim - 1
    idx = np.arange(k0, k1 + 1)
    V = np.full((len(idx), 5), np.nan)                # radial, normal, x, y, z
    count = np.zeros(len(idx), int)
    for j, c in enumerate(idx):
        m = k == c
        count[j] = int(m.sum())
        if count[j]:
            V[j] = np.median(A[m, 1:6], axis=0)
    have = ~np.isnan(V[:, 0])
    if have.sum() < 1:
        return None
    V = np.column_stack([np.interp(idx, idx[have], V[have, q]) for q in range(5)])
    if len(idx) >= 3:
        pad = (lambda v: np.r_[v[-1], v, v[0]]) if closed else (lambda v: np.r_[v[0], v, v[-1]])
        V = np.column_stack([np.convolve(pad(V[:, q]), np.ones(3) / 3, mode='valid') for q in range(5)])
    return k0, V[:, 0], V[:, 1], count, closed, w, n_rim, V[:, 2:5]


def _path(positions, closed):
    return np.vstack([positions, positions[:1]]) if closed else np.asarray(positions, float)


def rim_partials(rim_points, branches, a, normal=None, box=None):
    """Place the measured partials of one loop along its rim.

    rim_points: the loop contour; branches: dicts with 'points', 'burgers_type', 'burgers_vector' and optionally
    'line_id', 'method'; a: lattice constant.
    Returns None when no partial can be placed, else a dict:
      'partials': one per placed partial: points, closed, length, burgers_type, burgers_vector, line_ids,
                  methods, stations, cells, arc (start, end, in A along the rim), offset_radial_A and
                  offset_normal_A (median over its cells), ends (what each end joins: 'node', 'rim',
                  'partial'; None for a closed partial);
      'nodes': points where the ends of two or more partials meet;
      'rim_runs': rim stretches that stay drawn (fewer than two partials placed): arc, points, length;
      'split_spans': rim stretches with a placed partial: arc, points, length, partials (indices), state
                  ('pair' when two or more partials are placed somewhere on the stretch, else 'single');
      'compact_runs': rim stretches with none: arc, points, length;
      'rim_length', 'split_length', 'cell_A', 'unplaced' (line ids left as measured), 'version'.
    """
    rim = Rim(rim_points, normal, box)
    if rim.L <= 0 or len(rim.P) < 3:
        return None
    cell, reach = HCP_PARTIAL_RIM_CELL_A * a, HCP_PARTIAL_RIM_REACH_A * a
    placed, unplaced = [], []
    for b in branches:
        pts = np.asarray(b.get('points') if b.get('points') is not None else [], float)
        A = _stations(rim, pts, cell, reach) if pts.ndim == 2 and pts.shape[1] == 3 and len(pts) >= 2 else None
        if A is None:
            unplaced.append(b.get('line_id'))
            continue
        placed.append(dict(A=A, type=str(b.get('burgers_type')), vector=np.asarray(b.get('burgers_vector'), float),
                           ids=[b.get('line_id')], methods=[b.get('method') or 'field track']))
    # two measured paths of one partial type lying together are one partial
    merged = True
    while merged:
        merged = False
        for i in range(len(placed)):
            for j in range(i + 1, len(placed)):
                p, q = placed[i], placed[j]
                track_i, track_j = p['methods'] == ['field track'], q['methods'] == ['field track']
                if p['type'] != q['type'] and track_i == track_j:
                    continue
                ci, cj = _cells(rim, p['A'], cell), _cells(rim, q['A'], cell)
                if ci is None or cj is None:
                    continue
                n_rim = ci[6]
                ki = {int((ci[0] + m) % n_rim): m for m in range(len(ci[1]))}
                kj = {int((cj[0] + m) % n_rim): m for m in range(len(cj[1]))}
                shared = sorted(set(ki) & set(kj))
                if not shared:
                    continue
                sep = np.median([np.hypot(ci[1][ki[c]] - cj[1][kj[c]], ci[2][ki[c]] - cj[2][kj[c]]) for c in shared])
                if sep <= HCP_PARTIAL_MERGE_A * a:
                    if p['type'] != q['type']:       # a field-track candidate on a bond-circuit partial
                        keep, drop = (q, p) if track_i else (p, q)
                        keep.setdefault('tracks', []).append(dict(line_id=drop['ids'][0], burgers_type=drop['type']))
                        placed.remove(drop)
                        merged = True
                        break
                    B = q['A'].copy()                # bring the second path onto the first one's arc branch
                    B[:, 0] += rim.L * np.round((np.median(p['A'][:, 0]) - np.median(B[:, 0])) / rim.L)
                    p['A'] = np.vstack([p['A'], B])
                    p['ids'] += q['ids']
                    p['methods'] += q['methods']
                    p['tracks'] = p.get('tracks', []) + q.get('tracks', [])
                    del placed[j]
                    merged = True
                    break
            if merged:
                break
    partials, n_rim, w = [], None, None
    for p in placed:
        got = _cells(rim, p['A'], cell)
        if got is None or len(got[1]) < HCP_PARTIAL_MIN_CELLS:
            unplaced += p['ids']
            continue
        k0, r, h, count, closed, w, n_rim, positions = got
        pts = _path(positions, closed)
        partials.append(dict(points=pts, closed=bool(closed), length=float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()),
                             burgers_type=p['type'], burgers_vector=p['vector'].tolist(), line_ids=p['ids'],
                             methods=sorted(set(p['methods'])), stations=int(len(p['A'])), cells=int(len(r)),
                             arc=[float(k0 * w), float((k0 + len(r)) * w)],
                             offset_radial_A=float(np.median(r)), offset_normal_A=float(np.median(h)),
                             same_line_field_tracks=p.get('tracks', []),
                             _cells=[int((k0 + m) % n_rim) for m in range(len(r))], _k0=int(k0)))
    if not partials:
        return None
    cover = np.zeros(n_rim, int)
    owner = [[] for _ in range(n_rim)]
    for i, p in enumerate(partials):
        for c in p['_cells']:
            cover[c] += 1
            owner[c].append(i)

    # ends of the open partials: where each one leaves or rejoins the line it belongs to
    ends = []
    for i, p in enumerate(partials):
        p['ends'] = [None, None]
        if p['closed']:
            continue
        k0, n = p['_k0'], p['cells']
        ends.append(dict(partial=i, side=0, point=p['points'][0].copy(), s=k0 * w, beyond=(k0 - 1) % n_rim))
        ends.append(dict(partial=i, side=1, point=p['points'][-1].copy(), s=(k0 + n) * w, beyond=(k0 + n) % n_rim))
    group = list(range(len(ends)))

    def root(x):
        while group[x] != x:
            x = group[x]
        return x

    for x in range(len(ends)):
        for y in range(x + 1, len(ends)):
            if ends[x]['partial'] != ends[y]['partial'] and \
                    np.linalg.norm(ends[x]['point'] - ends[y]['point']) <= HCP_PARTIAL_NODE_A * a:
                group[root(y)] = root(x)
    nodes, anchors = [], {}
    for g in sorted({root(x) for x in range(len(ends))}):
        members = [x for x in range(len(ends)) if root(x) == g]
        if len(members) >= 2:
            at = np.mean([ends[x]['point'] for x in members], axis=0)
            # where the rim is drawn next to one of these ends, the node is the point where the partials
            # leave or rejoin the rim
            on_rim = [rim.at(ends[x]['s']) for x in members if cover[ends[x]['beyond']] < 2]
            if on_rim:
                at = min(on_rim, key=lambda q: float(np.linalg.norm(q - at)))
            nodes.append(dict(point=at, partials=sorted({ends[x]['partial'] for x in members}), on_rim=bool(on_rim)))
            for x in members:
                anchors[x] = ('node', at)
    bodies = [p['points'].copy() for p in partials]
    for x, e in enumerate(ends):
        if x in anchors:
            continue
        on_rim = rim.at(e['s'])
        if cover[e['beyond']] < 2:                   # the rim is drawn next to this end
            anchors[x] = ('rim', on_rim)
            continue
        best = None
        for j, body in enumerate(bodies):
            if j == e['partial']:
                continue
            d = np.linalg.norm(body - e['point'], axis=1)
            k = int(np.argmin(d))
            if d[k] <= HCP_PARTIAL_JOIN_A * a and (best is None or d[k] < best[0]):
                best = (float(d[k]), body[k])
        anchors[x] = ('partial', best[1]) if best is not None else ('rim', on_rim)
    for x, e in enumerate(ends):
        kind, at = anchors[x]
        p = partials[e['partial']]
        p['points'] = np.vstack([at, p['points']]) if e['side'] == 0 else np.vstack([p['points'], at])
        p['ends'][e['side']] = kind
    for p in partials:
        p['length'] = float(np.linalg.norm(np.diff(p['points'], axis=0), axis=1).sum())
        del p['_cells'], p['_k0']

    def runs(mask):
        """Maximal runs of True cells of the closed rim as (first cell, number of cells)."""
        if mask.all():
            return [(0, n_rim)]
        out, start = [], None
        first_false = int(np.argmin(mask))
        for step in range(n_rim):
            c = (first_false + step) % n_rim
            if mask[c] and start is None:
                start = (c, 0)
            if mask[c]:
                start = (start[0], start[1] + 1)
            elif start is not None:
                out.append(start)
                start = None
        if start is not None:
            out.append(start)
        return out

    def stretch(c0, n):
        """The rim itself from cell c0 over n cells: its end points and every rim vertex between them."""
        s0, s1 = c0 * w, (c0 + n) * w
        inner = sorted(v + turn * rim.L for turn in range(int(np.floor(s0 / rim.L)), int(np.floor(s1 / rim.L)) + 1)
                       for v in rim.s[:-1] if s0 + 1e-9 < v + turn * rim.L < s1 - 1e-9)
        pts = np.asarray([rim.at(x) for x in [s0] + inner + [s1]])
        return dict(arc=[float(s0), float(s1)], points=pts, length=float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()))

    split, compact = [], []
    for c0, n in runs(cover > 0):
        cells = [(c0 + m) % n_rim for m in range(n)]
        span = stretch(c0, n)
        span['partials'] = sorted({i for c in cells for i in owner[c]})
        span['state'] = 'pair' if max(cover[c] for c in cells) >= 2 else 'single'
        split.append(span)
    for c0, n in runs(cover == 0):
        compact.append(stretch(c0, n))
    rim_runs = [stretch(c0, n) for c0, n in runs(cover < 2)]
    if (cover < 2).all():                            # the whole rim stays: one closed line
        rim_runs[0]['points'] = np.vstack([rim_runs[0]['points'][:-1], rim_runs[0]['points'][:1]])
    return dict(version=VERSION, cell_A=float(w), rim_length=rim.L, split_length=float(sum(x['length'] for x in split)),
                partials=partials, split_spans=split, compact_runs=compact, rim_runs=rim_runs,
                rim_drawn_length=float(sum(x['length'] for x in rim_runs)),
                nodes=[dict(point=x['point'].tolist(), partials=x['partials'], on_rim=x['on_rim']) for x in nodes],
                unplaced=[i for i in unplaced if i is not None])


def loop_partial_rims(cascade):
    """Rim line models of every HCP loop that has measured partials: {(cluster id, loop list index): model}.
    Each partial is taken to the loop its record names as parent."""
    analysis = cascade.get('hcp_partial_analysis') or {}
    by_loop = {}
    for b in analysis.get('branches', []) or []:
        parent = b.get('parent') or {}
        if b.get('closed') is True or parent.get('cluster') is None or parent.get('loop_list_index') is None:
            continue
        by_loop.setdefault((str(parent['cluster']), int(parent['loop_list_index'])), []).append(b)
    if not by_loop:
        return {}
    a = float(cascade.get('lat_param') or 0.0)
    loops = {str(k): v for k, v in (cascade.get('loops') or {}).items()}
    out = {}
    for (cid, i), branches in by_loop.items():
        lst = loops.get(cid) or []
        if a <= 0 or i >= len(lst) or lst[i].get('points') is None:
            continue
        lp = lst[i]
        child = (lp.get('composite_child') or {}).get('role')
        if ((lp.get('composite') or {}).get('source') == 'basal_axial_rim'
                or child in ('component of basal disc', 'one-layer component of basal disc')
                or lp.get('small_unread') or (lp.get('collective') or {}).get('verdict') == 'not collective'):
            # The axial network already has measured banks. Independent field tracks
            # retain their native coordinates instead of being projected onto its halo.
            continue
        model = rim_partials(lp['points'], branches, a, normal=(lp.get('projection') or {}).get('normal'),
                             box=cascade.get('box'))
        if model is not None:
            out[(cid, i)] = model
    return out
