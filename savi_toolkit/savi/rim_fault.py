"""Fault content on the sides of FCC loops, and the junctions between fault strips
(partial mode only).

Perfect loops. A 1/2<110> loop with Burgers vector b has two {111} plane
families that contain b. A side of the loop lying in one of them can split into
two Shockley partials, b = v1 + v2, with a strip of stacking fault between them.
Across that strip the interlayer displacement jump is v1: b/2 along b plus
a/(2 sqrt6) across b, in the plane. The part across b is zero for a compact
perfect core, so its sum over the bonds of a side measures how much fault the
side carries:

    fault content = (site area / 3) * | sum_bonds J_perp / (a / (2 sqrt6)) |     [A^2]

(three bonds cross a {111} layer pair per site): the area a full intrinsic fault
with the same transverse slip would cover. Divided by the length of the side it
is an equivalent ribbon width.

Frank loops, either sign. An edge lying in an inclined {111} can split into a
stair-rod and a Shockley partial, b_F = 1/6<110> + v; see ``_frank_sides`` for
the test that tells glide on the inclined plane from the Frank core and from
the Frank fault's own layer. When the three faults over a vacancy Frank loop
close at an apex the object is a stacking-fault tetrahedron (``_tetrahedron``),
and a vacancy sheet too small for the Frank jump measurement is read from its
split rim (``_rim_split_frank``).

The jumps are AnuVikar's ``fault_jumps`` (every tested bond with |J| above the
node threshold, no magnitude or angle window), so nothing here opens the atom
file. A loop always gets its sides reported with these numbers, whether or not
the fault-patch stream accepted a patch there. Per plane family the loop has two
sides, one at each end of the loop along the plane normal; each is the strip of
largest fault content at that end, joined with adjacent layer pairs of the same
sense that hold at least one site of fault. An accepted ribbon patch that lies
on neither end (two loops read as one, a concave loop) gives an 'inner' side:
the bonds of its layer pair within one row of the patch and the neighbouring
bonds of the same sense that continue it.

State of a side, from the numbers:
  'ribbon'   an accepted fault patch of the stream lies on it;
  'spread'   no accepted patch; perfect loop: fault content of at least one
             faulted {111} site (FAULT_STEP); Frank loop: at least two connected
             clean fault sites;
  'compact'  less than that.

Along the rim of a perfect loop the same measure tells where a side is split and
where the rim is compact (``_rim_partition``): ``glide_sides['compact_runs']`` are
the compact stretches, the perfect segments between the split sides, each side has
its ``rim_spans``, and ``glide_sides['rim_partition']`` the lengths.

Fault strips away from every loop contour are read the same way from the raw
jumps (``_free_strips``): the contact of two loops read as one, a vacancy
object without a loop record.

Junctions: see ``_junctions``. A nearest-neighbour bond crosses two {111}
families, so one bond in three of a strip is also read on a second plane; this
cross-talk is about one sixth of the strip's content and is not removed.
"""
from __future__ import annotations

import itertools
import logging

import numpy as np

from .shockley_faults import (N111, V112, TOUCH_NN, FRANK_ZONE, LATTICE_SLACK, _mi, _unwrap_sheet, _site_order, _seg_dist,
                              _perfect_loops, _frank_loops, outside_frank_layers, reassign_frank_layer)

logger = logging.getLogger(__name__)

STATES = ('ribbon', 'spread', 'compact')
# A strip reaches a line when it has bonds within this many {111} rows of it. Bond midpoints sit
# at 0.5, 1.5, ... rows from a line in their plane, so two rows are the first two rows of bonds:
# the core of the line itself takes about a row on each side. Where the line falls on a row of
# bonds instead (rows at 0, 1, 2, ...), the row at exactly two rows is a third one and is outside:
# the reach is open at REACH_ROWS (LATTICE_SLACK).
REACH_ROWS = 2.0
# One faulted site, or one faulted bond, is counted from this fraction of its nominal fault content.
# A faulted bond does not carry the full nominal step in these crystals: 0.84 to 0.92 of it
# (stream patches, tetrahedron faces, one-site sides), so a floor at the nominal value turns away
# a side that holds exactly one faulted site.
FAULT_STEP = 0.75
# A clean fault bond on a side of a Frank loop (see _frank_sides): at least half a Shockley step
# along the partial that leaves a stair-rod, at most a quarter of the Frank core's normal step,
# at most 0.3 of a Shockley step across the partial; and the least group that counts as fault.
CLEAN_ALPHA = 0.5
CLEAN_BETA = 0.25
CLEAN_CROSS = 0.3
CLEAN_MIN_BONDS = 6
# A fault strip ends at a line when less than a third of its fault content within reach of the
# line lies past it. The core of the partial that bounds a fault spreads some jump past the line,
# so a little is always there; a fault with a third or more of its content on the far side has
# not ended at this line, and then neither the sense of its partial there nor a line is settled.
PAST_LINE = 1.0 / 3.0
# Clean bonds on one layer pair join when their midpoints are within 1.15 nn (bonds of one site or
# of neighbouring sites); bonds on adjacent layer pairs join within STEP_LINK nn, which follows a
# strip along an edge that steps from one {111} layer to the next (an edge along <112>). 1.5 nn is
# itself a distance between two such midpoints, and that pair is included (LATTICE_SLACK).
STEP_LINK = 1.5
# A face of a tetrahedron is closed when it holds more than half the fault a closed face holds.
TETRA_FILL = 0.5
# Along the rim of a perfect loop (see _rim_partition) the fault of a side is read per cell of one
# nn of rim, over RIM_WINDOW cells either side: three bonds make a site, so one cell alone holds a
# whole site or none of it by where the contour happens to pass. A side that reaches one row of
# fault nowhere ends where it falls to RIM_SHARE of its own largest width. A compact stretch needs
# COMPACT_MIN_CELLS cells to be a segment: one cell is the size of the node where two sides meet.
# A compact core crosses both glide planes, so a cell on it holds the bonds of a site on each:
# COMPACT_MIN_BONDS. On loops read as one loop every compact cell holds six or more (1,177 cells of
# the Cu benchmark); a contour that leaves the dislocation line holds fewer, and is not read.
RIM_WINDOW = 1
RIM_SHARE = 0.5
COMPACT_MIN_CELLS = 2
# Two sides whose ribbon widths in a cell differ by less than this (in rows) are equally wide there: the same
# field read on another machine differs in the last bits, and the cell's owner must not depend on them.
RIM_TIE_ROWS = 1e-9
COMPACT_MIN_BONDS = 6


def _strip_axis(P, nh, w):
    """Long in-plane axis of the bond midpoints P (m,3) on plane nh and their
    length along it, both weighted by the transverse jump w: sqrt(12) times the
    weighted standard deviation, which is the full length of a uniform row."""
    if len(P) < 2 or w.sum() <= 0:
        return None, 0.0
    w = w / w.sum()
    Q = P - (w[:, None] * P).sum(0)
    Q = Q - np.outer(Q @ nh, nh)
    ev, V = np.linalg.eigh((Q * w[:, None]).T @ Q)
    ax = V[:, -1]
    return ax, float(np.sqrt(12.0 * max(ev[-1], 0.0)))


def _side_record(n, end, idx, strips, mids, jpar, jperp, lay_height, const, b6, t):
    """Numbers of one side from its bonds (indices ``idx`` into the family arrays)."""
    a, nn, e, site_area, row = const['a'], const['nn'], const['e'], const['site_area'], const['row']
    nh = n / np.sqrt(3.0)
    rec = dict(plane=[int(x) for x in n], end=end, n_bonds=int(len(idx)), layer_heights=[float(lay_height[s]) for s in strips],
               fault_content=0.0, length=0.0, equivalent_width=0.0, equivalent_rows=0.0,
               transverse_fraction=None, parallel_fraction_median=None, coherence=None,
               leading_partial=None, trailing_partial=None, centroid=None, points=None,
               state='compact', ribbon_patch=None)
    if not len(idx):
        return rec
    P, jp, jt = mids[idx], jpar[idx], jperp[idx]
    content = site_area / 3.0 * abs(float(jt.sum()))
    wt = np.abs(jt)
    ax, ext = _strip_axis(P, nh, wt)
    length = ext + nn                       # one bond spacing for a single row
    cen = (wt[:, None] * P).sum(0) / wt.sum() if wt.sum() > 0 else P.mean(0)
    sp = 1.0 if jp.sum() >= 0 else -1.0
    st = 1.0 if jt.sum() >= 0 else -1.0
    v = np.rint(sp * b6 / 2.0 + st * (np.sqrt(6.0) / 2.0) * t).astype(int)
    lead = v.tolist() if any((v == w).all() for w in V112) and int(v @ n) == 0 else None
    rec.update(fault_content=float(content), length=float(length), equivalent_width=float(content / length),
               equivalent_rows=float(content / length / row),
               transverse_fraction=dict(median=float(np.median(np.abs(jt))), p90=float(np.percentile(np.abs(jt), 90)),
                                        max=float(np.abs(jt).max())),
               parallel_fraction_median=float(np.median(np.abs(jp))),
               coherence=float(abs(jt.sum()) / max(np.abs(jt).sum(), 1e-12)),
               leading_partial=lead,
               trailing_partial=(np.rint(sp * b6).astype(int) - v).tolist() if lead is not None else None,
               centroid=cen.tolist(),
               points=([(cen - 0.5 * length * ax).tolist(), (cen + 0.5 * length * ax).tolist()] if ax is not None else None),
               state='spread' if content >= FAULT_STEP * site_area else 'compact')
    rec['_P'], rec['_jt'], rec['_J6'] = P, jt, (v if lead is not None else None)
    return rec


def _junction_strips(side, n, idx, mids, jpar, jperp, layer, heights, const, b6, transverse):
    """Separate disconnected faults before attributing a junction to a loop side.

    The side still describes the whole end of the loop. At a contact each
    independently developed, connected strip supplies its own vector and
    crossing sense. A new component needs the same two-site bond population
    used for an independent strip. Keep the whole-side measurement where
    weak distributed displacements cannot resolve two separate faults.
    """
    if np.count_nonzero(np.abs(jperp[idx]) >= CLEAN_ALPHA) < 2 * CLEAN_MIN_BONDS:
        return
    strips = []
    for sign in (-1, 1):
        q = idx[sign * jperp[idx] > 0]
        if sign * jperp[q].sum() < 3 * FAULT_STEP:
            continue
        for group in _components(mids[q], 1.15 * const['nn'], layer[q], (STEP_LINK + LATTICE_SLACK) * const['nn']):
            bonds = q[group]
            if np.count_nonzero(sign * jperp[bonds] >= CLEAN_ALPHA) < CLEAN_MIN_BONDS:
                continue
            strips.append(bonds)
    if len(strips) > 1:
        side['_strips'] = [_side_record(n, side['end'], bonds, np.unique(layer[bonds]),
                                        mids, jpar, jperp, heights, const, b6, transverse)
                           for bonds in strips]


def _contour_centre(pts):
    """Centre of a loop contour: the mean of its vertices. A contour is stored closed, its first
    vertex repeated at the end; that vertex counts once, so the centre, and every size or distance
    taken from it, does not depend on where the list happens to start."""
    pts = np.asarray(pts, float)
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    return pts.mean(0)


def _family6(v):
    return '<' + ''.join(str(x) for x in sorted(np.abs(np.asarray(v, int)))) + '>'


JUNCTION_TYPES = {'<011>': '1/6<110>', '<002>': '1/3<100>', '<013>': '1/6<310>', '<123>': '1/6<321>',
                  '<112>': '1/6<112>', '<033>': '1/2<110>', '<222>': '1/3<111>'}


def _canonical(v):
    v = np.asarray(v, float)
    k = int(np.argmax(np.abs(v) > 1e-9))
    return v if v[k] > 0 else -v


def _junctions(entries, const, box):
    """Lines where sides on intersecting {111} planes meet, along n1 x n2.

    ``entries``: (loop key, side index, side record with its bonds, loop b in a/6).
    A circuit around the common line crosses each fault strip that ends on it
    once, so the line carries b = s1 J1 + s2 J2, with J the measured jump of a
    side (upper minus lower along its plane normal) and s the sense in which the
    circuit crosses that plane. A jump is measured from nearest sites, so it is
    defined up to its loop's Burgers vector (v and v - b are the same fault); the
    line vector is the shortest of b + sum k_l b_l over the loops involved.
    The sides may belong to one loop (a corner of its glide prism) or to several
    loops that touch. A line is listed when at least two sides on different planes have bonds
    within REACH_ROWS rows of it and those face each other along it. Every two such
    strips give one record (``line`` groups the records of one line; where two
    loops touch, up to four strips share it and strips of one loop and of both
    loops meet at once). Its state is 'junction' when both strips are faults in
    their own right (not compact), each reaches the stretch where they face each
    other with at least one bond-equivalent of fault of its own sense, and the vector is a
    product two Shockley partials can form (|b|^2 <= |v1|^2 + |v2|^2); else
    'weak'. A 'junction' is a locally resolved line: each strip has a bond of at
    least half a fault step there, and the two strips have such bonds at the same
    place along the line (``local_support: 'individual_bonds'``;
    ``resolved_points`` and ``resolved_length`` give that stretch). When the fault
    bonds of the two strips lie apart along the line ('bonds_apart') no line is
    resolved, and the record is 'provisional' or 'inferred' as below. When
    a strip has a third or more of its fault content there past the line
    ('fault_past_line'; each side then carries that share as ``fault_past_line``)
    the fault does not end at this line: the record is 'provisional' and no line is
    resolved. When
    one of them has none and only the summed jumps carry the reading
    ('integrated_only') the state is 'inferred': the displacements support a
    junction of that family at this place, but no line with that vector and extent
    is resolved; such a record stays in the list and is left out of the counts and
    lengths of lines. When one strip is a developed
    fault there (CLEAN_MIN_BONDS such bonds) and the other has none
    ('one_strip_only') the state is 'provisional': the line is the partial of the
    developed fault unless a second measurement shows the other fault (savi.fcc_rim_registry.support restores 'junction' when the stacking
    registry reads the same vector on these two faults). Bonds read on both planes (a bond crosses two {111} families) are
    left out of that count. The fault each strip carries in the facing stretch is given: two
    fault strips that end on one line leave their difference on it, and how far
    each is developed there is the measured part."""
    nn, site_area = const['nn'], const['site_area']
    # Bounds that sit on a lattice value are met with the lattice slack (see LATTICE_SLACK):
    # equality counts as met, in every frame alike, including both ends of a row. The reach is
    # the one open bound: a bond exactly REACH_ROWS from the line is outside it.
    tol = LATTICE_SLACK * nn
    reach = REACH_ROWS * const['row'] - tol
    # Native patch rows can arrive in a different order from the raw jump stream.
    # Pair each weight with its own midpoint before any centroid or signed sum.
    ordered = []
    for key, index, side, burgers in entries:
        if side.get('_J6') is not None and len(side['_P']):
            points, weights = side['_P'], side['_jt']
            sort = _site_order(points, nn * np.sqrt(2.0), weights)
            side = dict(side, _P=points[sort], _jt=weights[sort])
        ordered.append((key, index, side, burgers))
    entries = ordered
    cand = []
    for i, (k1, i1, s1, b1) in enumerate(entries):
        if s1.get('_J6') is None or not len(s1['_P']):
            continue
        P1 = _unwrap_sheet(s1['_P'], box)
        center1 = P1.mean(0)
        for j in range(i + 1, len(entries)):
            k2, i2, s2, b2 = entries[j]
            p1, p2 = np.asarray(s1['plane'], int), np.asarray(s2['plane'], int)
            if (p1 == p2).all() or (p1 == -p2).all() or s2.get('_J6') is None:
                continue
            n1, n2 = p1 / np.sqrt(3.0), p2 / np.sqrt(3.0)
            xi = _canonical(np.cross(n1, n2))
            xi /= np.linalg.norm(xi)
            P2 = center1 + _mi(s2['_P'] - center1, box)        # same periodic image
            if np.sqrt(((P1[:, None] - P2[None]) ** 2).sum(2)).min() > 2.3 * nn + tol:
                continue
            x0 = np.linalg.solve(np.array([n1, n2, xi]), np.array([float(np.mean(P1 @ n1)), float(np.mean(P2 @ n2)), 0.0]))
            ok = True
            ts = []
            for P, n in ((P1, n1), (P2, n2)):
                R = P - x0
                R = R - np.outer(R @ xi, xi) - np.outer(R @ n, n)
                m = np.linalg.norm(R, axis=1) <= reach
                ok &= bool(m.any())
                ts.append(P[m] @ xi if m.any() else np.zeros(1))
            if not ok or min(ts[0].max(), ts[1].max()) - max(ts[0].min(), ts[1].min()) < -1.15 * nn - tol:
                continue
            lo = max(ts[0].min(), ts[1].min())
            hi = min(ts[0].max(), ts[1].max())
            cand.append(dict(xi=xi, center=x0 + 0.5 * (lo + hi) * xi,
                             half_length=max(hi - lo, 0.0) / 2, members=[i, j]))
    # candidates on one line: same direction, lines within one nn of each other
    root = list(range(len(cand)))

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x
    for a in range(len(cand)):
        for b in range(a + 1, len(cand)):
            ca, cb = cand[a], cand[b]
            if abs(abs(ca['xi'] @ cb['xi']) - 1.0) > 1e-6:
                continue
            delta = _mi(cb['center'] - ca['center'], box)
            axial = delta @ ca['xi']
            if abs(axial) > ca['half_length'] + cb['half_length'] + 1.15 * nn + tol:
                continue
            distance = np.linalg.norm(delta - axial * ca['xi'])
            shared_strip = bool(set(ca['members']) & set(cb['members']))
            if distance <= (nn if shared_strip else 0.5 * nn) + tol:
                root[find(b)] = find(a)
    groups = {}
    for q in range(len(cand)):
        groups.setdefault(find(q), []).append(q)
    out = []
    for qs in groups.values():
        xi, ref = cand[qs[0]]['xi'], cand[qs[0]]['center']
        center = ref + np.mean([_mi(cand[q]['center'] - ref, box) for q in qs], axis=0)
        x0 = center - (center @ xi) * xi
        members = sorted({m for q in qs for m in cand[q]['members']})
        parts = []
        for m in members:
            k, idx, sd, b6 = entries[m]
            n = np.asarray(sd['plane'], float) / np.sqrt(3.0)
            P = ref + _mi(sd['_P'] - ref, box)
            R = P - x0
            R = R - np.outer(R @ xi, xi) - np.outer(R @ n, n)
            near = np.linalg.norm(R, axis=1) <= reach
            if not near.any():
                continue
            # fault of the side's own sense in the row at the line (where two loops touch, strips of
            # both senses can lie on one plane, and a signed sum would cancel them)
            sense = 1.0 if sd['_jt'].sum() >= 0 else -1.0
            w = np.clip(sense * sd['_jt'][near], 0.0, None)
            parts.append(dict(loop=k, side=idx, plane=sd['plane'], state=sd['state'], n_bonds=int(near.sum()),
                              strip_centroid=sd.get('centroid'),
                              partial_a6=np.asarray(sd['_J6'], int).tolist(),
                              corner_fault_content=float(site_area / 3.0 * w.sum()),
                              _b=b6, _J=sd['_J6'], _t=P[near] @ xi, _w=w, _Q=P[near],
                              _u=R[near] @ np.cross(n, xi),      # across the line, in the strip's plane
                              _s=1.0 if np.cross(xi, R.mean(0)) @ n >= -tol else -1.0))
        if len({tuple(_canonical(q['plane'])) for q in parts}) < 2:
            continue

        # every two strips on different planes that face each other along the line are one record:
        # a line shared by two loops that touch holds up to four strips, where strips of one loop
        # and strips of the two loops meet at once, and no single pair can be singled out
        def facing(q1, q2):
            lo, hi = max(q1['_t'].min(), q2['_t'].min()), min(q1['_t'].max(), q2['_t'].max())
            # a nearest-neighbour bond crosses two {111} families, so a bond at the line can be read on
            # both planes; such a bond is one bond, not two strips, and counts for neither
            same = np.sqrt(((q1['_Q'][:, None] - q2['_Q'][None]) ** 2).sum(2)) < 1e-6
            own = (~same.any(1), ~same.any(0))
            sel = [m & (q['_t'] >= lo - 0.5 * nn - tol) & (q['_t'] <= hi + 0.5 * nn + tol) for q, m in zip((q1, q2), own)]
            c = [float(site_area / 3.0 * q['_w'][m].sum()) for q, m in zip((q1, q2), sel)]
            # fault bonds there: at least half the fault step on the bond (as CLEAN_ALPHA)
            nb = [int((q['_w'][m] >= CLEAN_ALPHA).sum()) for q, m in zip((q1, q2), sel)]
            # where along the line each strip has its fault bonds
            ends = [(float(t.min()), float(t.max())) if len(t) else None
                    for t in (q['_t'][m][q['_w'][m] >= CLEAN_ALPHA] for q, m in zip((q1, q2), sel))]
            return c, lo, hi, int(same.any(1).sum()), nb, ends, sel
        line = len({j.get('line') for j in out})
        for i1, q1 in enumerate(parts):
            for i2 in range(i1 + 1, len(parts)):
                q2 = parts[i2]
                if tuple(_canonical(q1['plane'])) == tuple(_canonical(q2['plane'])):
                    continue
                jc, lo, hi, shared, nb, ends, sel = facing(q1, q2)
                if hi - lo < -1.15 * nn - tol:
                    continue
                raw = np.rint(q1['_s'] * q1['_J'] + q2['_s'] * q2['_J']).astype(int)
                Bs = [np.array(v, int) for v in {tuple(np.rint(q['_b']).astype(int)) for q in (q1, q2)} if any(v)]
                best = raw
                for ks in itertools.product((-2, -1, 0, 1, 2), repeat=len(Bs)):
                    v = raw + sum(k * B for k, B in zip(ks, Bs))
                    if (int(v @ v), tuple(-v)) < (int(best @ best), tuple(-best)):
                        best = v
                fam = _family6(best)
                # a junction when both strips are faults in their own right (not compact), each reaches
                # the stretch where they face each other with at least one bond-equivalent of fault of its own sense
                # (FAULT_STEP), and the
                # vector is one two Shockley partials can form: |b|^2 <= |v1|^2 + |v2|^2 (Frank's rule;
                # 12 in (a/6)^2). Two fault strips that end on one line leave their difference on it.
                real = (q1['state'] != 'compact' and q2['state'] != 'compact'
                        and min(jc) >= FAULT_STEP * site_area / 3.0
                        and best.any() and int(best @ best) <= 12)
                # One strip a developed fault at the line (the six half-step bonds that make a strip a
                # fault in its own right, CLEAN_MIN_BONDS) and the other without a single such bond: at
                # the resolution that shows the first fault the second is not seen, and the partial that
                # bounds the first leaves sub-half-step jumps on the other plane through its line by
                # itself. The sum of such jumps cannot stand for a second fault; the vector stays on
                # record as 'provisional'. Where neither strip is developed (a corner of a loop too
                # small for either fault to develop) the summed jumps support a junction family there,
                # not a locally resolved line with that vector and extent: state 'inferred'.
                # A resolved line also needs the two faults at the same place: the stretches of the line
                # along which each strip has its fault bonds must meet (within half a nearest-neighbour
                # distance, the spacing of bond midpoints along a row). Fault bonds of the two strips at
                # opposite ends of the facing stretch ('bonds_apart') are one fault here and another
                # there: at each end the line is the partial of the fault that is developed there.
                # And each fault must end there. Along the stretch where both strips have fault bonds, the
                # share of a strip's fault content that lies past the line, on the side away from the
                # strip, is measured; a strip with a third or more of it there (PAST_LINE) continues
                # through the line ('fault_past_line'). Two faults that cross leave no junction, and a
                # strip present on both sides has no settled side from which to take the sense of its
                # partial, so the vector is 'provisional' and no line is resolved.
                together = None
                past = [0.0, 0.0]
                if real and min(nb):
                    r_lo, r_hi = max(ends[0][0], ends[1][0]), min(ends[0][1], ends[1][1])
                    together = bool(r_hi - r_lo >= -0.5 * nn - tol)
                    if together:
                        a0, a1 = min(r_lo, r_hi) - 0.5 * nn, max(r_lo, r_hi) + 0.5 * nn
                        for k, (q, m) in enumerate(zip((q1, q2), sel)):
                            m = m & (q['_t'] >= a0 - tol) & (q['_t'] <= a1 + tol)
                            side = q['_s'] * q['_u']
                            near_side, far_side = q['_w'][m & (side > tol)].sum(), q['_w'][m & (side < -tol)].sum()
                            past[k] = float(far_side / (near_side + far_side)) if near_side + far_side > 0 else 0.0
                apart = together is False
                through = bool(together) and max(past) >= PAST_LINE
                one_sided = real and (min(nb) == 0 or apart) and max(nb) >= CLEAN_MIN_BONDS
                resolved = bool(together) and not through
                pub = [{k: v for k, v in q.items() if not k.startswith('_')} for q in (q1, q2)]
                for q, c, k, far, strip, mask in zip(pub, jc, nb, past, (q1, q2), sel):
                    q['facing_samples'] = np.column_stack((strip['_Q'][mask], strip['_w'][mask])).tolist()
                    q['facing_fault_content'] = c
                    q['facing_fault_bonds'] = k
                    if together:
                        q['fault_past_line'] = far
                out.append(dict(loops=sorted({q['loop'] for q in pub}), sides=pub, line=line, n_strips=len(parts),
                                shared_bonds=shared,
                                local_support=(('individual_bonds' if resolved else 'fault_past_line' if through else
                                                'bonds_apart' if apart else
                                                'one_strip_only' if one_sided else 'integrated_only')
                                               if real else 'below_threshold'),
                                line_direction=[int(x) for x in np.rint(xi * np.sqrt(2.0))],
                                burgers_a6=best.tolist(),
                                type=('none' if not best.any() else JUNCTION_TYPES.get(fam, '1/6' + fam)),
                                length=float(max(hi - lo, 0.0) + nn), position=(x0 + xi * 0.5 * (lo + hi)).tolist(),
                                state=('weak' if not real else 'junction' if resolved else
                                       'provisional' if one_sided or through else 'inferred')))
                if resolved:
                    # the resolved line is the stretch where both strips have fault bonds; `length` and
                    # `position` above describe the whole stretch where the strips face each other
                    out[-1].update(resolved_points=[(x0 + xi * a0).tolist(), (x0 + xi * a1).tolist()],
                                   resolved_length=float(a1 - a0))
    return out


def _end_strips(strips, lay_height, csum, hc, site_area):
    """The side at each end of a loop along a plane normal: the layer pair of
    largest fault content there, joined with adjacent layer pairs of the same
    sense that hold at least one site. Yields (end, member layers)."""
    for end, keep in (('lower', lambda l: lay_height[l] < hc), ('upper', lambda l: lay_height[l] >= hc)):
        cand = [l for l in strips if keep(l)]
        if not cand:
            yield end, []
            continue
        peak = max(cand, key=lambda l: (abs(csum[l]), -abs(l)))
        members = [peak]
        if abs(csum[peak]) >= site_area:
            for step in (-1, 1):                           # adjacent layer pairs
                l = peak + step
                while l in strips and keep(l) and csum[l] * csum[peak] > 0 and abs(csum[l]) >= site_area:
                    members.append(l)
                    l += step
        yield end, sorted(members)


def _mark_patches(sides, patches, ref, box, d111):
    """A side is a 'ribbon' when an accepted stream patch lies on its plane and layer pair."""
    for k, rb in enumerate(patches):
        rp = np.asarray(rb.get('plane', [0, 0, 0]), int)
        rpts = np.asarray(rb.get('points') if rb.get('points') is not None else [], float)
        if len(rpts) == 0:
            continue
        rc = ref + _mi(rpts.mean(0) - ref, box)
        for sd in sides:
            sn = np.asarray(sd['plane'], int)
            if not ((rp == sn).all() or (rp == -sn).all()) or not sd['layer_heights']:
                continue
            hh = float(rc @ (sn / np.sqrt(3.0)))
            if min(abs(hh - x) for x in sd['layer_heights']) < 0.5 * d111:
                sd['state'] = 'ribbon'
                sd['ribbon_patch'] = rb.get('patch_index', k)


def _components(P, link, layer=None, step_link=None):
    """Groups of points connected through neighbours within ``link``; index arrays, largest first.
    With ``layer`` (layer pair of each bond) points on the same layer pair join within ``link`` and
    points on adjacent layer pairs within ``step_link``: a strip along a stepped edge."""
    P = np.asarray(P, float).reshape(-1, 3)
    if not len(P):
        return []
    adj = np.sqrt(((P[:, None] - P[None]) ** 2).sum(2))
    if layer is None:
        adj = adj <= link
    else:
        dl = np.abs(np.asarray(layer)[:, None] - np.asarray(layer)[None])
        adj = ((dl == 0) & (adj <= link)) | ((dl == 1) & (adj <= step_link))
    seen = np.zeros(len(P), bool)
    out = []
    for s0 in range(len(P)):
        if seen[s0]:
            continue
        stack, grp = [s0], []
        seen[s0] = True
        while stack:
            u = stack.pop()
            grp.append(u)
            for w in np.nonzero(adj[u] & ~seen)[0]:
                seen[w] = True
                stack.append(int(w))
        out.append(np.array(sorted(grp), int))
    return sorted(out, key=lambda g: (-len(g), int(g[0])))


def _frank_family(n, b6):
    """Inclined {111} plane n oriented with b_F.n > 0, and the Shockley v on it that leaves a
    stair-rod (b_F - v = 1/6<110>); None for the habit plane."""
    if abs(int(n @ b6)) == 6:
        return None
    n = n * (1 if n @ b6 > 0 else -1)
    vs = [w for w in V112 if int(w @ n) == 0 and _family6(np.rint(b6).astype(int) - w) == '<011>']
    return (n, np.asarray(vs[0], float)) if vs else None


def _frank_parts(J, nh, vh, const):
    """Split jumps J (m,3) across an inclined plane into alpha (fault part, units of a Shockley
    step along v), beta (Frank part, units of its normal step d111/3) and the in-plane part
    across v (units of a Shockley step): J = alpha v + beta b_F + cross."""
    beta = J @ nh / (const['d111'] / 3.0)
    alpha = J @ vh / const['bp'] - (4.0 / 3.0) * beta
    cross = np.linalg.norm(J - np.outer(J @ nh, nh) - np.outer(J @ vh, vh), axis=1) / const['bp']
    return alpha, beta, cross


def _clean(alpha, beta, cross):
    return (alpha >= CLEAN_ALPHA) & (np.abs(beta) <= CLEAN_BETA) & (cross <= CLEAN_CROSS)


def _frank_sides(lp, b6, pts, FJ, box, const, near, patches):
    """Sides of a Frank loop (either sign) on the three inclined {111} planes.

    An edge of a Frank loop (b_F = 1/3<111>) lying in an inclined {111} plane can
    split into a stair-rod left on the edge and a Shockley partial v that moves
    out on that plane, b_F = 1/6<110> + v, with a fault strip between them
    (Silcox-Hirsch; carried to the end on a vacancy loop it gives a stacking-fault
    tetrahedron). Across that strip the jump is v, in the plane.

    A compact Frank edge also shows a jump along the direction of v on the same
    plane, because b_F itself has an in-plane part there (4/3 of v) next to one
    third of a layer spacing normal to the plane, and every bond that touches the
    missing or inserted layer carries the Frank fault's own displacement. So a
    split is read only from bonds that can testify to glide on the inclined
    plane. A measured jump is written J = alpha v + beta b_F + cross, and a bond
    is a clean fault bond when
      it lies outside the loop's own fault layer (FRANK_ZONE),
      alpha >= CLEAN_ALPHA   (at least half a Shockley step, in the sense that leaves a stair-rod),
      |beta| <= CLEAN_BETA   (no Frank part to speak of),
      cross <= CLEAN_CROSS   (along v, not another direction).
    The side is the largest connected group of clean bonds at that end of the
    loop (joined within a layer pair and across a step to the next one, see
    STEP_LINK); its fault content is (site area / 3) sum(alpha). State 'spread' when the
    group holds at least CLEAN_MIN_BONDS bonds (two faulted sites, the stream's own
    patch floor), 'ribbon' when an accepted stream patch outside the fault layer
    lies on it, else 'compact'. ``core_inclusive_content`` is the older number,
    (site area / 3) |sum alpha| over every bond at that end, fault layer included;
    it does not separate a split edge from a compact one and decides nothing.
    The same test serves both loop signs, so no assumption is made about which
    loops split."""
    nn, d111, site_area = const['nn'], const['d111'], const['site_area']
    ref = _contour_centre(pts)
    sides, n_rim = [], 0
    mids_all = ref + _mi(FJ[:, :3] - ref, box) if len(FJ) else None
    for n in N111:
        fam = _frank_family(n, b6)
        if fam is None:
            continue
        n, v = fam
        nh, vh = n / np.sqrt(3.0), v / np.linalg.norm(v)
        base = dict(plane=[int(x) for x in n], n_bonds=0, layer_heights=[], fault_content=0.0, length=0.0,
                    equivalent_width=0.0, equivalent_rows=0.0, clean_bonds=0, clean_bonds_total=0,
                    core_inclusive_content=0.0,
                    fault_fraction=None, core_fraction_median=None, coherence=None, leading_partial=None,
                    stair_rod_a6=None, centroid=None, points=None, state='compact', ribbon_patch=None)
        if mids_all is None:
            sides += [dict(base, end=end) for end in ('lower', 'upper')]
            continue
        h = FJ[:, 3:6] @ n
        sel = near & (np.abs(h) == 2)
        mids = mids_all[sel]
        J = np.sign(h[sel])[:, None] * FJ[sel, 6:9]
        alpha, beta, cross = _frank_parts(J, nh, vh, const)
        outside = outside_frank_layers(mids, ref, b6, const['a'], box)
        clean = outside & _clean(alpha, beta, cross)
        n_rim += int(sel.sum())
        height = (mids - ref) @ nh
        for end, sgn in (('lower', -1.0), ('upper', 1.0)):
            at = sgn * height > 0 if sgn > 0 else height <= 0
            rec = dict(base, end=end, n_bonds=int(at.sum()), clean_bonds_total=int((at & clean).sum()),
                       core_inclusive_content=float(site_area / 3.0 * abs(float(alpha[at].sum()))) if at.any() else 0.0)
            q = np.nonzero(at & clean)[0]
            groups = _components(mids[q], 1.15 * nn, np.floor(height[q] / d111).astype(int), (STEP_LINK + LATTICE_SLACK) * nn)
            if groups:
                idx = q[groups[0]]
                P, al = mids[idx], alpha[idx]
                content = site_area / 3.0 * float(al.sum())
                ax, ext = _strip_axis(P, nh, al)
                length = ext + nn
                cen = (al[:, None] * P).sum(0) / al.sum()
                lead = v.astype(int)
                rec.update(clean_bonds=int(len(idx)),
                           layer_heights=sorted({round(float(x), 6) for x in
                                                 (np.floor(height[idx] / d111) + 0.5) * d111 + float(ref @ nh)}),
                           fault_content=float(content), length=float(length), equivalent_width=float(content / length),
                           equivalent_rows=float(content / length / const['row']),
                           fault_fraction=dict(median=float(np.median(al)), p90=float(np.percentile(al, 90)), max=float(al.max())),
                           core_fraction_median=float(np.median(np.abs(beta[idx]))), coherence=1.0,
                           leading_partial=lead.tolist(), stair_rod_a6=(np.rint(b6).astype(int) - lead).tolist(),
                           centroid=cen.tolist(),
                           points=([(cen - 0.5 * length * ax).tolist(), (cen + 0.5 * length * ax).tolist()] if ax is not None else None),
                           state='spread' if len(idx) >= CLEAN_MIN_BONDS else 'compact')
                rec['_P'], rec['_jt'], rec['_J6'] = P, al, lead
                # The split runs along the edge as far as clean bonds on the group's own layer
                # pairs follow it at one station (one nn) after another, a single empty station
                # bridged: temperature takes single bonds out of the clean test and cuts a strip
                # in two that way.
                edge = _canonical(np.cross(b6 / np.linalg.norm(b6), nh))
                edge = edge / np.linalg.norm(edge)
                level = np.floor(height / d111).astype(int)
                every = np.nonzero(at & clean & np.isin(level, np.unique(level[idx])))[0]
                station = np.floor((mids[every] - cen) @ edge / nn + 0.5).astype(int)
                held = set(station.tolist())
                lo = hi = 0
                own = np.floor((P - cen) @ edge / nn + 0.5).astype(int)
                lo, hi = int(own.min()), int(own.max())
                while lo - 1 in held or lo - 2 in held:
                    lo -= 1 if lo - 1 in held else 2
                while hi + 1 in held or hi + 2 in held:
                    hi += 1 if hi + 1 in held else 2
                keep = (station >= lo) & (station <= hi)
                rec['_E'], rec['_Ea'] = mids[every[keep]], alpha[every[keep]]
            sides.append(rec)
    # an accepted stream patch of this loop's rim (outside the fault layer) makes its side a ribbon
    for k, rb in enumerate(patches):
        rp = np.asarray(rb.get('plane', [0, 0, 0]), int)
        rpts = np.asarray(rb.get('points') if rb.get('points') is not None else [], float)
        if len(rpts) == 0:
            continue
        rc = ref + _mi(rpts.mean(0) - ref, box)
        for sd in sides:
            sn = np.asarray(sd['plane'], int)
            if not ((rp == sn).all() or (rp == -sn).all()):
                continue
            hh = float((rc - ref) @ (sn / np.sqrt(3.0)))
            if (hh > 0) != (sd['end'] == 'upper'):
                continue
            if sd['layer_heights'] and min(abs(hh + float(ref @ (sn / np.sqrt(3.0))) - x) for x in sd['layer_heights']) > 0.5 * d111:
                continue
            sd['state'] = 'ribbon'
            sd['ribbon_patch'] = rb.get('patch_index', k)
    state = next((st for st in STATES if any(sd['state'] == st for sd in sides)), 'compact')
    return dict(kind='frank', status='ok' if n_rim else 'no_jumps', state='dissociated' if state == 'ribbon' else state,
                burgers=[int(x) for x in np.rint(b6 / 2.0)], n_rim_bonds=n_rim, sides=sides, junctions=[],
                fault_content_total=float(sum(sd['fault_content'] for sd in sides)),
                remainder=dict(n_strips=0, fault_content_total=0.0, largest=0.0),
                units=dict(site_area=site_area, row_spacing=const['row'], shockley=const['bp'], core_normal_step=d111 / 3.0,
                           clean_alpha=CLEAN_ALPHA, clean_beta=CLEAN_BETA, clean_cross=CLEAN_CROSS,
                           clean_min_bonds=CLEAN_MIN_BONDS, fault_layer_zone=FRANK_ZONE))


def _rim_split_frank(cascade, FJ, box, const, touch):
    """Vacancy sheets the Frank jump measurement did not take, read from their split rim.

    AnuVikar measures the Frank jump of a vacancy sheet only when the sheet holds
    at least 16 sites and six atoms per layer can be sampled near its axis. A
    sheet on one {111} layer without that measurement can still show what it is: if its edges are
    split, each inclined plane carries a clean fault strip whose Shockley vector
    is the one that leaves a stair-rod with b_F = 1/3<111> along the sheet normal
    (one direction and sense out of twelve on that plane). A sheet with such a
    strip (CLEAN_MIN_BONDS connected clean bonds) on all three inclined families
    is recorded as a vacancy Frank loop, ``line_source`` and ``burgers_method``
    'rim_split': three independent measured vectors that agree with one b_F.
    Sheets considered: in a cluster where the Frank jump could not be measured at
    all, net vacancies (not the empty sites that
    displaced atoms leave behind) on one {111} layer,
    connected through nearest neighbours, at least six, not already in a loop
    and not already a host of the jump measurement. Every sheet considered is
    listed in ``cascade['rim_split_frank']`` with its verdict."""
    from .fcc_vacancy_frank import _loop_record
    from .contour_geometry import LOOP_ALPHA, LOOP_INFLATION, one_image
    out = []
    loops = cascade.setdefault('loops', {})
    stale = False
    for key in list(loops):                       # this stage may have run before
        kept = [lp for lp in loops[key] if lp.get('line_source') != 'rim_split']
        if len(kept) != len(loops[key]):
            stale = True
            loops[key] = kept
            for q, lp in enumerate(kept):
                lp['loop_index'] = q

    def restat():
        # as the pipeline computes them: over the defect loops, before the Shockley stage adds its own
        if stale or added:
            from .interface import analyze_loop_lengths
            cascade['loop_stats'] = analyze_loop_lengths(dict(cascade, loops={k: v for k, v in loops.items() if k != 'shockley'}))
    added = False
    coords = cascade.get('coords') or []
    if not len(FJ) or not coords:
        restat()
        return out
    a, nn, d111 = const['a'], const['nn'], const['d111']
    taken = {int(x) for lst in loops.values() for lp in lst or [] for x in (lp.get('coord_indices') or [])}
    measured = set()
    for h in (cascade.get('frank_jump') or {}).get('hosts') or []:
        taken |= {int(x) for x in h.get('coord_indices') or []}
        measured.add(str(h.get('cluster')))
    for cid, members in (cascade.get('clusters') or {}).items():
        if str(cid) in measured:
            # the Frank jump was measured in this cluster (on the whole of it or on its sheet part):
            # what is left over lies among that sheet's own faults and is not read from them
            continue
        # net vacancies only (column 5, surviving): a displaced atom also leaves an empty site, paired
        # with an interstitial, and the faces of a fault are full of those
        ids = [int(q) for q in members if int(q) not in taken and not coords[int(q)][3] and coords[int(q)][4]
               and coords[int(q)][5]]
        if len(ids) < 6:
            continue
        P0 = np.asarray([coords[q][:3] for q in ids], float)
        P0 = P0[0] + _mi(P0 - P0[0], box)
        best = None
        for n in N111:
            nh = n / np.sqrt(3.0)
            lay = np.rint((P0 - P0[0]) @ nh / d111).astype(int)
            for l in set(lay.tolist()):
                q = np.nonzero(lay == l)[0]
                for g in _components(P0[q], 1.05 * nn):
                    if len(g) >= 6 and (best is None or len(g) > len(best[1])):
                        best = (n, q[g])
        if best is None:
            continue
        n, g = best
        sheet = [ids[q] for q in g]
        host = dict(coord_indices=sheet, center=P0[g].mean(0).tolist(), normal=(n / np.sqrt(3.0)).tolist(), sign=-1,
                    pca_normal_alignment=1.0, thickness_rms=0.0, projected_hull_area=None, radius_quantile_80=None)
        key = next((k for k in loops if str(k) == str(cid)), str(cid))
        rec = _loop_record(cascade, host, [], LOOP_ALPHA, LOOP_INFLATION, len(loops.get(key) or []))
        entry = dict(cluster=str(cid), count=len(sheet), plane=[int(x) for x in n], families=0, sides=0, verdict='no_contour')
        if rec is not None:
            pts = one_image(rec['points'], box)
            b6 = 2.0 * n
            near = _seg_dist(_contour_centre(pts) + _mi(FJ[:, :3] - _contour_centre(pts), box), pts, np.roll(pts, -1, axis=0)) <= touch
            sides = _frank_sides(rec, b6, pts, FJ, box, const, near, [])['sides']
            split = [sd for sd in sides if sd['state'] != 'compact']
            fam = {tuple(_canonical(sd['plane'])) for sd in split}
            entry.update(families=len(fam), sides=len(split), verdict='frank' if len(fam) == 3 else 'rim_not_split')
            if len(fam) == 3:
                rec.update(line_source='rim_split', burgers_method='rim_split', burgers_confidence=1.0,
                           projection=dict(rec['projection'], source='rim_split_sheet'))
                rec['rim_split'] = dict(count=len(sheet), families=3, sides=len(split))
                rec.pop('frank_jump', None)
                loops.setdefault(key, []).append(rec)
                entry.update(loop_index=rec['loop_index'], length=rec['length'])
                added = True
        out.append(entry)
    restat()
    return out


def _periodic_layer_groups(points, normal, box, a, link):
    """Connected bonds on one {111} layer pair, with a continuous image per component."""
    from scipy.spatial import cKDTree

    if not len(points):
        return
    periodic = box > 0
    P = points.copy()
    P[:, periodic] %= box[periodic]
    # Translation by one periodic box shifts a Miller layer index by its signed
    # number of conventional cells. Compare the two labels in the neighbour image.
    cells = np.rint(box / a).astype(int)
    scale = np.full(3, 1.0 / a)
    scale[periodic] = cells[periodic] / box[periodic]
    layer = np.floor(P @ (normal * scale)).astype(int)
    pairs = cKDTree(P, boxsize=box).query_pairs(link, output_type='ndarray')
    delta = P[pairs[:, 1]] - P[pairs[:, 0]]
    images = np.rint(delta / np.where(periodic, box, np.inf)).astype(int)
    same = layer[pairs[:, 1]] - layer[pairs[:, 0]] == images @ (cells * normal)
    adj = [[] for _ in points]
    for (i, j), image in zip(pairs[same], images[same]):
        adj[i].append((j, -image))
        adj[j].append((i, image))
    seen = np.zeros(len(P), bool)
    offset = np.zeros((len(P), 3), int)
    for first in np.lexsort(P.T[::-1]):
        if seen[first]:
            continue
        stack, group = [first], []
        seen[first] = True
        while stack:
            i = stack.pop()
            group.append(i)
            for j, shift in adj[i]:
                if not seen[j]:
                    offset[j] = offset[i] + shift
                    seen[j] = True
                    stack.append(j)
        ids = np.array(group)
        yield ids, P[ids] + offset[ids] * box


def _free_strips(FJ, box, const, free, patches):
    """Fault strips in the raw jumps that belong to no loop side and to no stream patch.

    The stream accepts a bond only within 30 % of a full Shockley step, so a
    narrow fault away from a loop contour goes unseen the same way a narrow
    ribbon on a loop does: the contact of two loops read as one (the strips lie
    inside the contour), a vacancy object that has no loop record. Here a bond
    is a clean fault bond of plane n and Shockley v when its jump has at least
    CLEAN_ALPHA of a Shockley step along v, at most CLEAN_CROSS across v in the
    plane, and at most CLEAN_BETA of d111/3 normal to the plane. A strip is a
    group of CLEAN_MIN_BONDS or more such bonds of one v, connected on one layer
    pair. ``free``: mask of the bonds that no loop side holds and that do not lie
    in a Frank loop's own layer. A strip most of whose bonds lie on an accepted
    stream patch of the same plane is left to that patch."""
    nn, d111, bp, site_area = const['nn'], const['d111'], const['bp'], const['site_area']
    out = []
    if not len(FJ) or not free.any():
        return out
    pm = []
    for p in patches:
        U = np.asarray(p.get('units') or [], float)
        if len(U) and p.get('plane') is not None:
            pm.append((tuple(int(x) for x in _canonical(p['plane'])), U[:, 4:7]))
    for n in N111:
        nh = n / np.sqrt(3.0)
        h = FJ[:, 3:6] @ n
        sel = np.nonzero(free & (np.abs(h) == 2))[0]
        if not len(sel):
            continue
        J = np.sign(h[sel])[:, None] * FJ[sel, 6:9]
        beta = J @ nh / (d111 / 3.0)
        Jt = J - np.outer(J @ nh, nh)
        P = FJ[sel, :3]
        for v in V112:
            if int(v @ n) != 0:
                continue
            vh = v / np.linalg.norm(v)
            al = Jt @ vh / bp
            cross = np.linalg.norm(Jt - np.outer(Jt @ vh, vh), axis=1) / bp
            ok = (al >= CLEAN_ALPHA) & (np.abs(beta) <= CLEAN_BETA) & (cross <= CLEAN_CROSS)
            q = np.flatnonzero(ok)
            for g, Q in _periodic_layer_groups(P[q], n, box, const['a'], 1.15 * nn):
                if len(g) < CLEAN_MIN_BONDS:
                    continue
                on_patch = any(pl == tuple(int(x) for x in _canonical(n)) and
                               (np.linalg.norm(_mi(Q[:, None] - U[None], box), axis=2).min(1) <= 0.6 * nn).mean() >= 0.5
                               for pl, U in pm)
                if on_patch:
                    continue
                w = al[q[g]]
                layer = np.floor(np.mean(Q @ nh) / d111)
                out.append(dict(plane=[int(x) for x in n], variant=[int(x) for x in v], n_bonds=int(len(g)),
                                fault_content=float(site_area / 3.0 * w.sum()), layer_height=float((layer + 0.5) * d111),
                                centroid=Q.mean(0).tolist(), state='strip', _P=Q, _jt=w, _J6=np.asarray(v, int)))
    return out


def _plane_point(planes):
    """Point where three planes (unit normal, offset) meet."""
    return np.linalg.solve(np.array([p[0] for p in planes]), np.array([p[1] for p in planes]))


def _tetrahedron(lp, b6, pts, FJ, box, const, sides=()):
    """How far the three inclined faults over a vacancy Frank loop close into a tetrahedron.

    When all three edges of a triangular vacancy Frank loop split, the three
    Shockley partials move up the inclined planes on the same side of the loop,
    meet in pairs along three stair-rods and end in an apex: a stacking-fault
    tetrahedron, four faulted {111} faces and six 1/6<110> edges, with no Frank
    and no Shockley line left. Measured here: on each side of the loop, the layer
    pair of each inclined family that carries most fault (sum of alpha > 0 over
    the bonds around the loop); the apex where those three planes meet; the
    tetrahedron they form with the loop's plane (edge L from the apex height);
    per face, ``fill`` = fault content / area of the face less one bond row
    along each edge (the stair-rod cores), and ``apex_gap_rows`` = distance from
    the apex to the nearest clean fault bond, in bond rows.

    State 'closed' when every face has fill >= TETRA_FILL (more than half of what
    a closed face holds), apex gap <= 2 REACH_ROWS (a point within REACH_ROWS of
    both upper edges is that far from the apex) and no side of the loop is split
    towards the other side of its plane (a tetrahedron stands on one side of its
    base; a hexagonal loop splits alternate edges up and down and is no
    tetrahedron however small it is); else 'open'. The edge in atoms
    also gives the vacancy count such a tetrahedron holds by construction,
    n (n + 1) / 2, to set against the count in the loop."""
    a, nn, d111, site_area, row = (const[k] for k in ('a', 'nn', 'd111', 'site_area', 'row'))
    ref = _contour_centre(pts)
    n0 = b6 / np.linalg.norm(b6)
    R = float(np.linalg.norm(pts - ref, axis=1).max())
    M = ref + _mi(FJ[:, :3] - ref, box)
    # the apex of a tetrahedron on a base of circumradius R is 1.41 R from the centre of the base
    region = np.linalg.norm(M - ref, axis=1) <= 1.5 * R + 2.0 * nn
    fams = []
    for n in N111:
        fam = _frank_family(n, b6)
        if fam is None:
            continue
        n, v = fam
        nh, vh = n / np.sqrt(3.0), v / np.linalg.norm(v)
        h = FJ[:, 3:6] @ n
        sel = region & (np.abs(h) == 2)
        J = np.sign(h[sel])[:, None] * FJ[sel, 6:9]
        alpha, beta, cross = _frank_parts(J, nh, vh, const)
        P = M[sel]
        lay = np.floor((P - ref) @ nh / d111).astype(int)
        sheets = {int(l): (float(site_area / 3.0 * np.clip(alpha[lay == l], 0.0, None).sum()), P[lay == l],
                           alpha[lay == l], _clean(alpha, beta, cross)[lay == l]) for l in set(lay.tolist())}
        fams.append((n, nh, v.astype(int), sheets))
    best, both = None, {}
    for side in (1, -1):
        pick = []
        for n, nh, v, sheets in fams:
            cand = [(sh[0], -abs(l), l) for l, sh in sheets.items() if (l + 0.5) * side > 0]
            if not cand:
                break
            l = max(cand)[2]
            pick.append((n, nh, v, l, sheets[l]))
        if len(pick) < 3:
            continue
        planes = [(p[1], float(p[1] @ ref) + (p[3] + 0.5) * d111) for p in pick]
        apex = _plane_point(planes)
        height = float((apex - ref) @ n0) * side
        if height <= 0:
            continue
        edge = height * np.sqrt(1.5)
        inset = max(edge - 2.0 * np.sqrt(3.0) * row, 0.0)
        area = np.sqrt(3.0) / 4.0 * inset ** 2
        faces = []
        for (n, nh, v, l, (content, P, al, cl)), pl in zip(pick, planes):
            gap = float(np.linalg.norm(P[cl] - apex, axis=1).min() / row) if cl.any() else None
            faces.append(dict(plane=[int(x) for x in n], partial=v.tolist(), layer_height=float(pl[1]),
                              n_bonds=int(len(P)), clean_bonds=int(cl.sum()), fault_content=float(content),
                              fill=float(content / area) if area > 0 else 0.0, apex_gap_rows=gap))
        rec = dict(side=side, apex=apex, height=height, edge=edge, faces=faces, planes=planes, pick=pick,
                   min_fill=min(f['fill'] for f in faces),
                   max_gap=max((f['apex_gap_rows'] if f['apex_gap_rows'] is not None else np.inf) for f in faces))
        other = 'lower' if side > 0 else 'upper'
        rec['opposite_split'] = sum(sd.get('end') == other and sd.get('state') != 'compact' for sd in sides)
        rec['closed'] = bool(rec['min_fill'] >= TETRA_FILL and rec['max_gap'] <= 2.0 * REACH_ROWS
                             and not rec['opposite_split'])
        # of the two sides of the loop: the one that closes, else the one whose weakest face holds more fault
        rec['key'] = (rec['closed'], min(f['fault_content'] for f in faces))
        both[side] = rec
        if best is None or rec['key'] > best['key']:
            best = rec
    count = int(lp.get('component_size') or len(lp.get('coord_indices') or []))
    if best is None:
        return dict(state='open', vacancies=count, faces=[], min_fill=0.0, max_apex_gap_rows=None)
    closed = best['closed']
    ne = best['edge'] / nn
    # a reading only: the loop's own vacancies can be fewer than those inside its tetrahedron
    vacancy_ratio = count / (ne * (ne + 1.0) / 2.0) if ne > 0 else 0.0
    base = (n0, float(n0 @ ref))
    planes = best['planes']
    verts = [_plane_point([base, planes[(k + 1) % 3], planes[(k + 2) % 3]]) for k in range(3)]
    b_int = np.rint(b6).astype(int)
    edges = []
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        vk, vi, vj = (np.asarray(best['faces'][q]['partial'], int) for q in (k, i, j))
        # base edge of face k: the stair-rod left by the split of the Frank edge, b_F - v_k
        edges.append(dict(kind='base', planes=[best['faces'][k]['plane'], [int(x) for x in np.rint(n0 * np.sqrt(3.0))]],
                          burgers_a6=(b_int - vk).tolist(), points=[verts[i].tolist(), verts[j].tolist()]))
        # upper edge between faces i and j, from the apex to the base corner they share: v_i - v_j
        edges.append(dict(kind='upper', planes=[best['faces'][i]['plane'], best['faces'][j]['plane']],
                          burgers_a6=(vi - vj).tolist(), points=[best['apex'].tolist(), verts[k].tolist()]))
    for e in edges:
        e['type'] = JUNCTION_TYPES.get(_family6(e['burgers_a6']), '1/6' + _family6(e['burgers_a6']))
        e['length'] = float(np.linalg.norm(np.subtract(*e['points'])))
    return dict(state='closed' if closed else 'open', apex_side=int(best['side']), apex=best['apex'].tolist(),
                vertices=[best['apex'].tolist()] + [x.tolist() for x in verts],
                edge_length=float(best['edge']), edge_atoms=float(ne), vacancies=count,
                vacancies_by_construction=float(ne * (ne + 1.0) / 2.0), vacancy_ratio=float(vacancy_ratio),
                faces=best['faces'], edges=edges, min_fill=float(best['min_fill']),
                opposite_split_sides=int(best['opposite_split']),
                other_side=(dict(min_fill=float(both[-best['side']]['min_fill']), edge_atoms=float(both[-best['side']]['edge'] / nn),
                                 max_apex_gap_rows=(float(both[-best['side']]['max_gap'])
                                                    if np.isfinite(both[-best['side']]['max_gap']) else None))
                            if -best['side'] in both else None),
                max_apex_gap_rows=(float(best['max_gap']) if np.isfinite(best['max_gap']) else None),
                units=dict(fill_closed=TETRA_FILL, apex_gap_closed_rows=2.0 * REACH_ROWS, row_spacing=row))


def _inside_tetrahedron(P, verts, margin):
    """Mask of points P inside the tetrahedron ``verts`` (4,3), grown by ``margin``."""
    V = np.asarray(verts, float)
    c = V.mean(0)
    ok = np.ones(len(P), bool)
    for k in range(4):
        f = np.delete(V, k, axis=0)
        n = np.cross(f[1] - f[0], f[2] - f[0])
        n /= np.linalg.norm(n)
        if (c - f[0]) @ n > 0:
            n = -n
        ok &= (P - f[0]) @ n <= margin
    return ok


def _cyclic_runs(mask):
    """Runs of True cells on a closed rim, as (first cell, number of cells)."""
    n = len(mask)
    if mask.all():
        return [(0, n)]
    seam = int(np.flatnonzero(~mask)[0])
    runs, k = [], 0
    while k < n:
        if mask[(seam + k) % n]:
            first = k
            while k < n and mask[(seam + k) % n]:
                k += 1
            runs.append(((seam + first) % n, k - first))
        else:
            k += 1
    return runs


def _rim_cells(points, box, nn):
    """A closed rim cut into cells of equal arc length, about one nearest-neighbour distance each:
    (number of cells, cell length, point at an arc length, cell nearest to each of some points);
    None for a rim of fewer than three steps."""
    P = np.asarray(points, float)
    steps = _mi(np.diff(P, axis=0), box) if len(P) > 1 else np.empty((0, 3))
    if len(P) and np.linalg.norm(_mi(P[-1] - P[0], box)) > 1e-6 * nn:
        steps = np.vstack([steps, _mi(P[0] - P[-1], box)])
    steps = steps[np.linalg.norm(steps, axis=1) > 1e-9]
    if len(steps) < 3:
        return None
    verts = P[0] + np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])
    seg = np.linalg.norm(steps, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    n = max(3, int(round(total / nn)))
    cl = total / n

    def at(x):
        x = x % total
        j = min(int(np.searchsorted(cum, x, side='right')) - 1, len(seg) - 1)
        return verts[j] + steps[j] * ((x - cum[j]) / seg[j])

    def cells_of(M):
        M = np.asarray(M, float).reshape(-1, 3)
        station, best = np.zeros(len(M)), np.full(len(M), np.inf)
        for j in range(len(seg)):
            off = _mi(M - verts[j], box)
            t = np.clip(off @ steps[j] / seg[j] ** 2, 0.0, 1.0)
            d = np.linalg.norm(off - t[:, None] * steps[j], axis=1)
            closer = d < best
            best[closer], station[closer] = d[closer], cum[j] + t[closer] * seg[j]
        return np.minimum((station / cl).astype(int), n - 1)

    return n, cl, at, cells_of


def _cell_owner(owners, widths):
    """The side that owns a rim cell several sides split: the widest ribbon there; among sides equally
    wide within RIM_TIE_ROWS, the first in the loop's side order (an integer order: plane family, then end)."""
    top = max(widths)
    return min(k for k, w in zip(owners, widths) if w >= top - RIM_TIE_ROWS)


def _rim_pieces(labels, min_cells=COMPACT_MIN_CELLS):
    """The closed rim as runs of equal per-cell labels: ([[label, x0, x1], ...], nodes), x in cells,
    in order round the rim, each run ending where the next starts (the last one wraps past n).
    A run shorter than ``min_cells`` between two others is the node where they meet: it is shared
    at its middle between them, so the lines on either side end at one point (nodes lists what
    was shared). A rim of one label is one run [label, 0, n]."""
    n = len(labels)
    starts = [q for q in range(n) if labels[q] != labels[q - 1]]
    if not starts:
        return [[labels[0], 0.0, float(n)]], []
    runs = []
    for i, s0 in enumerate(starts):
        e = starts[(i + 1) % len(starts)]
        runs.append([labels[s0], float(s0), float(e if e > s0 else e + n)])
    nodes = []
    while len(runs) > 1:
        short = [i for i, r in enumerate(runs) if r[2] - r[1] < min_cells]
        if not short:
            break
        i = min(short, key=lambda q: (runs[q][2] - runs[q][1], q))
        label, x0, x1 = runs[i]
        nodes.append(dict(label=label, cells=float(x1 - x0), x=float(0.5 * (x0 + x1))))
        if len(runs) == 2:
            other = runs[1 - i]
            return [[other[0], other[1], other[1] + float(n)]], nodes
        prev, nxt = runs[i - 1], runs[(i + 1) % len(runs)]
        mid = 0.5 * (x0 + x1)
        prev[2] += mid - x0
        nxt[1] -= x1 - mid
        del runs[i]
        j = i - 1 if i > 0 else len(runs) - 1          # the run before the shared node
        k = i % len(runs)                                 # the run after it
        if j != k and runs[j][0] == runs[k][0]:
            runs[j][2] += runs[k][2] - runs[k][1]
            del runs[k]
    return runs, nodes


def _cells_between(x0, x1, n):
    """Rim cells (mod n) touched by the stretch [x0, x1) in cell units."""
    return [q % n for q in range(int(np.floor(x0 + 1e-9)), int(np.ceil(x1 - 1e-9)))]


def _rim_line(x0, x1, cl, at):
    """Points along the rim from x0 to x1 (cells), through every cell boundary between them."""
    inner = [float(q) for q in range(int(np.floor(x0)) + 1, int(np.ceil(x1)))]
    return [at(x * cl).tolist() for x in [x0] + inner + [x1]]


def _partial_paths(sd, x0, x1, n, cl, at, cells_of, row, box):
    """The two Shockley partials of one split stretch [x0, x1) (cells) of a perfect rim, from the
    side's own bonds.

    The ribbon lies on the side's glide plane across the rim. Per rim cell of the stretch, the
    bonds that carry at least half a Shockley step (in the side's own sense) are read across the
    line, in the glide plane: each partial lies half a row beyond the outermost of them on its
    side (bond midpoints sit at 0.5, 1.5, ... rows from a line in their plane), read over
    RIM_WINDOW cells either side; both partials start and end on the rim at the ends of the
    stretch, where they meet the compact rim or the next side. Returns two paths or None when the
    stretch holds no such bond."""
    P = np.asarray(sd['_P'], float)
    jt = np.asarray(sd['_jt'], float)
    strong = (1.0 if jt.sum() >= 0 else -1.0) * jt >= 0.5
    cells = _cells_between(x0, x1, n)
    if not strong.any() or not cells:
        return None
    nh = np.asarray(sd['plane'], float) / np.sqrt(3.0)
    cell_of = cells_of(P)
    hi, lo = np.full(len(cells), np.nan), np.full(len(cells), np.nan)
    centres, across = [], []
    for i, q in enumerate(cells):
        a_, b_ = max(float(np.floor(x0)) + i, x0), min(float(np.floor(x0)) + i + 1, x1)
        x = 0.5 * (a_ + b_) * cl
        c0 = at(x)
        t = at(x + 0.4 * cl) - at(x - 0.4 * cl)
        u = np.cross(nh, t / np.linalg.norm(t))
        centres.append(c0)
        across.append(u)
        here = strong & (cell_of == q)
        if here.any():
            d = _mi(P[here] - c0, box) @ u
            hi[i], lo[i] = float(d.max()) + 0.5 * row, float(d.min()) - 0.5 * row
    held = np.flatnonzero(~np.isnan(hi))
    if not len(held):
        return None
    m = len(cells)
    hi = np.interp(np.arange(m), held, hi[held])
    lo = np.interp(np.arange(m), held, lo[held])
    window = range(-RIM_WINDOW, RIM_WINDOW + 1)
    smooth = lambda y: np.array([np.mean([y[min(max(q + k, 0), m - 1)] for k in window]) for q in range(m)])
    hi, lo = smooth(hi), smooth(lo)
    start, end = at(x0 * cl), at(x1 * cl)
    return [[start.tolist()] + [(c + h * u).tolist() for c, h, u in zip(centres, side, across)] + [end.tolist()]
            for side in (hi, lo)]


def _path_length(p):
    return float(np.linalg.norm(np.diff(np.asarray(p, float), axis=0), axis=1).sum())


def _split_spans(sides, n, cl, at, cells_of, nn):
    """Where each side that is not compact is split along the rim (sets its 'rim_spans' and its
    per-cell ribbon width '_rows'); returns the number of split sides over every cell. See
    ``_rim_partition`` for the measure."""
    window = range(-RIM_WINDOW, RIM_WINDOW + 1)
    covered = np.zeros(n, int)
    for sd in sides:
        sd.pop('rim_spans', None)
        sd.pop('_rows', None)
        if sd.get('state') == 'compact' or sd.get('_P') is None or not len(sd['_P']):
            continue
        jt = np.asarray(sd['_jt'], float)
        sense = 1.0 if jt.sum() >= 0 else -1.0
        rows = np.bincount(cells_of(sd['_P']), weights=sense * jt, minlength=n) / 3.0 * nn / cl
        rows = sum(np.roll(rows, k) for k in window) / len(window)
        sd['_rows'] = rows
        peak = float(rows.max())
        if peak <= 0:
            continue
        floor = min(FAULT_STEP, RIM_SHARE * peak)
        reach, seed = rows >= floor, rows >= min(FAULT_STEP, peak)
        spans = []
        for first, count in _cyclic_runs(reach):
            cells = (first + np.arange(count)) % n
            if not seed[cells].any():
                continue
            covered[cells] += 1
            spans.append(dict(points=[at(first * cl).tolist(), at((first + count) * cl).tolist()], cells=int(count),
                              length=float(count * cl), width_rows=float(rows[cells].max()), first_cell=int(first),
                              start=float(first), end=float(first + count)))
        sd['rim_spans'] = spans
        sd['rim_floor_rows'] = float(floor)
    return covered


def _frank_lines(pts, box, const, b6, sides):
    """Line model of the rim of a Frank loop: where it is still a Frank line, and the
    stair-rod and the Shockley partial of every split edge, as one connected network.

    On a split edge the Frank line has become two lines, b_F = 1/6<110> + 1/6<112>: the
    stair-rod stays on the loop's edge, the Shockley partial bounds the fault strip that
    has moved out on the inclined plane. Where a side is split is measured from its clean
    fault bonds along the edge: they span a stretch of the line where the inclined plane
    meets the loop's sheet (half a nearest-neighbour distance beyond the first and the last
    bond, the bonds being that far apart). The rim is cut into the cells of ``_rim_cells``;
    the cells nearest to that stretch are claimed by the side, a cell claimed by two sides
    goes to the side whose stretch passes nearer, and the cells no side claims are the Frank
    line. A run shorter than COMPACT_MIN_CELLS cells is the node where its neighbours meet and
    is shared between them (``_rim_pieces``), so every piece starts where the one before it
    ends. Each stair-rod runs along the rim over its side's cells. Its Shockley partial leaves
    and rejoins the rim at the ends of the stair-rod; in between, per rim cell, it lies on the
    inclined plane half a row beyond the outermost clean bond (bond midpoints sit at 0.5, 1.5,
    ... rows from a line in their plane), read over RIM_WINDOW cells either side.

    ``sides`` carry '_E' (midpoints of the clean bonds along the edge). Every stair-rod keeps
    the measured stretch as ``bond_extent``. Returns dict(frank, stair_rods, shockley, nodes,
    lengths) with points and lengths in A, or None for a rim of fewer than three steps.
    """
    nn, row = const['nn'], const['row']
    rim = _rim_cells(pts, box, nn)
    if rim is None:
        return None
    n, cl, at, cells_of = rim
    normal = np.asarray(b6, float) / np.linalg.norm(b6)
    centre = _contour_centre(pts)
    rim_pts = np.array([at((q + 0.5) * cl) for q in range(n)])
    claim, measured = {}, {}
    for k, sd in enumerate(sides):
        if sd.get('state') == 'compact' or sd.get('stair_rod_a6') is None or sd.get('_E') is None:
            continue
        inclined = np.asarray(sd['plane'], float) / np.sqrt(3.0)
        axis = _canonical(np.cross(normal, inclined))
        axis = axis / np.linalg.norm(axis)
        P = np.asarray(sd['_E'], float)
        mid = np.asarray(sd['centroid'], float)
        # the clean bonds live on the inclined ribbon, outside the Frank layer; the edge they
        # split lies where that ribbon meets the loop's sheet
        toward_base = normal - (normal @ inclined) * inclined
        origin = mid + ((centre - mid) @ normal) * toward_base / (toward_base @ normal)
        along = (P - origin) @ axis
        lo, hi = float(along.min()) - 0.5 * nn, float(along.max()) + 0.5 * nn
        m = max(1, int(round((hi - lo) / nn)))
        a0, a1 = origin + lo * axis, origin + hi * axis
        cells = np.unique(cells_of(origin + np.outer(np.linspace(lo, hi, 2 * m + 1), axis)))
        d = _seg_dist(centre + _mi(rim_pts[cells] - centre, box), a0[None], a1[None]) if len(cells) else []
        claim[k] = dict(zip(cells.tolist(), np.atleast_1d(d).tolist()))
        measured[k] = dict(inclined=inclined, axis=axis, P=P, points=[a0.tolist(), a1.tolist()], length=float(hi - lo))
    labels = []
    for q in range(n):
        owners = [(claim[k][q], k) for k in claim if q in claim[k]]
        labels.append(('stair', min(owners)[1]) if owners else 'frank')
    pieces, nodes = _rim_pieces(labels)
    for nd in nodes:
        nd['point'] = at(nd['x'] * cl).tolist()
    frank, stair, shockley = [], [], []
    for label, x0, x1 in pieces:
        line = _rim_line(x0, x1, cl, at)
        if label == 'frank':
            frank.append(dict(points=line, cells=float(x1 - x0), length=float((x1 - x0) * cl)))
            continue
        k = label[1]
        sd, ms = sides[k], measured[k]
        stair.append(dict(side=k, plane=sd['plane'], burgers_a6=sd['stair_rod_a6'], length=float((x1 - x0) * cl),
                          cells=float(x1 - x0), line_direction=np.rint(ms['axis'] * np.sqrt(2.0)).astype(int).tolist(),
                          points=line, bond_extent=dict(points=ms['points'], length=ms['length'])))
        P = ms['P']
        cell_of = cells_of(P)
        cells = _cells_between(x0, x1, n)
        reach, stations, outs = np.full(len(cells), np.nan), [], []
        for i, q in enumerate(cells):
            a_, b_ = max(float(np.floor(x0)) + i, x0), min(float(np.floor(x0)) + i + 1, x1)
            x = 0.5 * (a_ + b_) * cl
            c0 = at(x)
            t = at(x + 0.4 * cl) - at(x - 0.4 * cl)
            o = np.cross(ms['inclined'], t / np.linalg.norm(t))
            o /= np.linalg.norm(o)
            here = cell_of == q
            if (_mi(P - c0, box) @ o).mean() < 0:
                o = -o
            stations.append(c0)
            outs.append(o)
            if here.any():
                reach[i] = max(float((_mi(P[here] - c0, box) @ o).max()), 0.0) + 0.5 * row
        held = np.flatnonzero(~np.isnan(reach))
        if len(held):
            m = len(cells)
            reach = np.interp(np.arange(m), held, reach[held])
            # read over RIM_WINDOW cells either side, as the widths along a perfect rim are
            wide = np.concatenate([[0.0] * RIM_WINDOW, reach, [0.0] * RIM_WINDOW])
            reach = np.array([wide[q:q + 2 * RIM_WINDOW + 1].mean() for q in range(m)])
            path = [line[0]] + [(c + r * o).tolist() for c, r, o in zip(stations, reach, outs)] + [line[-1]]
            shockley.append(dict(side=k, plane=sd['plane'], burgers_a6=sd['leading_partial'], length=_path_length(path),
                                 width_rows=float(reach.max() / row), points=path))
    if not stair:
        frank = [dict(points=_rim_line(0.0, float(n), cl, at), cells=float(n), length=float(n * cl))]
    return dict(frank=frank, stair_rods=stair, shockley=shockley, nodes=nodes, cells=int(n), cell_length=float(cl),
                contested_length=float(sum(sum(1 for k in claim if q in claim[k]) > 1 for q in range(n)) * cl),
                lengths={'1/3<111>': float(sum(r['length'] for r in frank)),
                         '1/6<110>': float(sum(r['length'] for r in stair)),
                         '1/6<112>': float(sum(r['length'] for r in shockley))})


def _rim_partition(points, box, const, sides, families=()):
    """Where the rim of a perfect loop is split and where it is compact, as one connected network.

    The rim is cut into cells of equal arc length, about one nearest-neighbour
    distance each. Every bond of a side that is not compact goes to the cell
    nearest to it, and the fault content of the side per cell, read over RIM_WINDOW
    cells either side, is the width of its ribbon there in {111} rows (signed with
    the side's own sense, so the elastic jumps of a compact core cancel and a single
    bond thrown by temperature does not count). A side is split where that width
    is at least one row (FAULT_STEP), and a side that reaches a row nowhere but is
    spread by its whole content is split where it holds at least RIM_SHARE of its
    own largest width. This is the same measure that gives the side its state, read
    along the rim. The rim outside every split side is compact where the field shows
    the core: a cell with at least COMPACT_MIN_BONDS jump bonds on the glide planes.
    A cell with fewer is not read (a contour that leaves the line), and counts as
    neither.

    Every cell has one owner: a cell that two sides split goes to the side whose ribbon
    is wider there. A run shorter than COMPACT_MIN_CELLS cells is the node where its
    neighbours meet and is shared between them (``_rim_pieces``); so every split stretch,
    compact run and unread stretch starts where the one before it ends. Each split stretch
    of a side carries its two partials (``_partial_paths``), which leave and rejoin the rim
    at its ends; a stretch whose ribbon nowhere holds half a Shockley step has no measured
    partial and keeps only its ``line`` along the rim (the pair unresolved). Sides inside the contour (``end`` 'inner', two loops read as one) keep their
    own spans and partials and own no rim cells.

    ``sides`` carry '_P' and '_jt' (bond midpoints and signed transverse fractions);
    each split side gets 'rim_spans'. ``families`` lists (plane, midpoints) of every
    bond of the loop on a glide plane, for the count and the positions of the bonds
    in a compact run. Returns (compact runs, summary); no runs for a rim with no
    split side (the loop itself is the perfect line) or split all the way round.
    """
    nn, row = const['nn'], const.get('row')
    rim = _rim_cells(points, box, nn)
    if rim is None:
        return [], None
    n, cl, at, cells_of = rim
    covered = _split_spans(sides, n, cl, at, cells_of, nn)
    bonds = [(np.asarray(plane, int).tolist(), np.asarray(M, float).reshape(-1, 3), cells_of(M)) for plane, M in families]
    per_cell = sum((np.bincount(c, minlength=n) for _, _, c in bonds), np.zeros(n, int))
    compact = (covered == 0) & (per_cell >= COMPACT_MIN_BONDS)
    outer = [k for k, sd in enumerate(sides) if sd.get('rim_spans') and sd.get('end') != 'inner']
    span_cells = {k: {int((sp['first_cell'] + i) % n) for sp in sides[k]['rim_spans'] for i in range(sp['cells'])}
                  for k in outer}
    labels, contested = [], 0
    for q in range(n):
        owners = [k for k in outer if q in span_cells[k]]
        contested += len(owners) > 1
        if owners:
            labels.append(('split', _cell_owner(owners, [float(sides[k]['_rows'][q]) for k in owners])))
        else:
            labels.append('compact' if compact[q] else 'unread')
    pieces, nodes = _rim_pieces(labels)
    for nd in nodes:
        nd['point'] = at(nd['x'] * cl).tolist()
    for k in outer:
        sides[k]['rim_spans'] = []
    runs, unread = [], []
    for label, x0, x1 in pieces:
        cells = _cells_between(x0, x1, n)
        if label == 'compact':
            inside = np.zeros(n, bool)
            inside[cells] = True
            runs.append(dict(points=_rim_line(x0, x1, cl, at), cells=float(x1 - x0), length=float((x1 - x0) * cl),
                             min_bonds=int(per_cell[cells].min()), source='side_fault_spans',
                             field_planes=[dict(plane=plane, bond_midpoints=sorted(M[inside[c]].tolist()))
                                           for plane, M, c in bonds]))
        elif label == 'unread':
            unread.append(dict(points=_rim_line(x0, x1, cl, at), length=float((x1 - x0) * cl)))
        else:
            k = label[1]
            sd = sides[k]
            sd['rim_spans'].append(dict(points=[at(x0 * cl).tolist(), at(x1 * cl).tolist()], line=_rim_line(x0, x1, cl, at),
                                        cells=float(x1 - x0),
                                        length=float((x1 - x0) * cl), width_rows=float(sd['_rows'][cells].max()),
                                        first_cell=int(np.floor(x0)) % n, start=float(x0), end=float(x1)))
    for sd in sides:
        for sp in sd.get('rim_spans') or []:
            if row is None:
                continue
            paths = _partial_paths(sd, sp['start'], sp['end'], n, cl, at, cells_of, row, box)
            if paths is not None:
                sp['partials'] = [dict(points=p, length=_path_length(p)) for p in paths]
                sp['partials_a6'] = [sd.get('leading_partial'), sd.get('trailing_partial')]
            if sd.get('end') == 'inner':
                sp['inner'] = True
    split = [p for p in pieces if p[0] not in ('compact', 'unread')]
    summary = dict(cells=n, cell_length=cl, split_length=float(sum((x1 - x0) * cl for _, x0, x1 in split)),
                   partial_length=float(sum(p['length'] for sd in sides for sp in sd.get('rim_spans') or []
                                            for p in sp.get('partials') or [])),
                   contested_length=float(contested * cl), overlap_length=float(contested * cl),
                   compact_length=float(sum(r['length'] for r in runs)),
                   unread_length=float(sum(u['length'] for u in unread)), unread=unread, nodes=nodes)
    if not split or not runs:
        return [], summary
    return runs, summary


def _loop_sides(lp, b6, pts, FJ, box, const, near, raw_patches=()):
    a, nn, d111, e, half_b, site_area = (const[k] for k in ('a', 'nn', 'd111', 'e', 'half_b', 'site_area'))
    ref = _contour_centre(pts)
    bhat = b6 / np.linalg.norm(b6)
    sides, rest_n, rest_total, rest_max = [], 0, 0.0, 0.0
    n_rim = 0
    fam = {}
    if len(FJ):
        mids_all = ref + _mi(FJ[:, :3] - ref, box)
    for n in N111:
        if int(n @ b6) != 0:
            continue
        nh = n / np.sqrt(3.0)
        t = np.cross(nh, bhat)
        if not len(FJ):
            sides += [_side_record(n, end, np.array([], int), [], None, None, None, {}, const, b6, t)
                      for end in ('lower', 'upper')]
            continue
        h = FJ[:, 3:6] @ n
        sel = near & (np.abs(h) == 2)
        mids = mids_all[sel]
        J = np.sign(h[sel])[:, None] * FJ[sel, 6:9]          # upper minus lower along n
        jpar, jperp = J @ bhat / half_b, J @ t / e
        n_rim += int(sel.sum())
        height = mids @ nh
        hc = float(ref @ nh)
        layer = np.rint((height - height.min()) / d111).astype(int) if len(height) else np.array([], int)
        strips = {}
        for q, l in enumerate(layer):
            strips.setdefault(int(l), []).append(q)
        lay_height = {l: float(np.mean(height[q])) for l, q in strips.items()}
        csum = {l: site_area / 3.0 * float(jperp[q].sum()) for l, q in strips.items()}
        used = set()
        for end, members in _end_strips(strips, lay_height, csum, hc, site_area):
            used.update(members)
            idx = np.array(sorted(q for l in members for q in strips[l]), int)
            side = _side_record(n, end, idx, members, mids, jpar, jperp, lay_height, const, b6, t)
            _junction_strips(side, n, idx, mids, jpar, jperp, layer, lay_height, const, b6, t)
            sides.append(side)
        fam[tuple(int(x) for x in n)] = dict(n=n, t=t, mids=mids, jpar=jpar, jperp=jperp, strips=strips,
                                             lay_height=lay_height, used=used)
        for l in strips:
            if l not in used:
                rest_n += 1
                rest_total += abs(csum[l])
                rest_max = max(rest_max, abs(csum[l]))
    _mark_patches(sides, lp.get('ribbons') or [], ref, box, d111)
    # a ribbon patch that is on neither end (a loop made of two that touch, a concave loop):
    # the bonds of its layer pair within one row of the patch are an inner side
    taken = {sd['ribbon_patch'] for sd in sides if sd['ribbon_patch'] is not None}
    for k, rb in enumerate(lp.get('ribbons') or []):
        pk = rb.get('patch_index', k)
        if pk in taken or pk is None or pk >= len(raw_patches):
            continue
        key = tuple(int(x) for x in rb.get('plane', (0, 0, 0)))
        F = fam.get(key) or fam.get(tuple(-x for x in key))
        U = np.asarray(raw_patches[pk].get('units') or [], float)
        if F is None or not len(U) or not len(F['mids']):
            continue
        M = ref + _mi(U[:, 4:7] - ref, box)
        hh = float(np.mean(M @ (F['n'] / np.sqrt(3.0))))
        lay = [l for l in F['strips'] if abs(F['lay_height'][l] - hh) < 0.5 * d111 and l not in F['used']]
        if not lay:
            continue
        q = np.array(F['strips'][lay[0]], int)
        Q = F['mids'][q]
        close = np.sqrt(((Q[:, None] - M[None]) ** 2).sum(2)).min(1) <= 1.15 * nn
        if not close.any():
            continue
        # the strip continues from the patch through neighbouring bonds of the same sense: the patch
        # holds only the bonds near a full Shockley step, the strip also its weaker edge
        sense = np.sign(F['jperp'][q][close].sum()) or 1.0
        same = sense * F['jperp'][q] > 0
        dq = np.sqrt(((Q[:, None] - Q[None]) ** 2).sum(2)) <= 1.15 * nn
        grown = True
        while grown:
            add = same & ~close & (dq & close[None]).any(1)
            grown = bool(add.any())
            close |= add
        sd = _side_record(F['n'], 'inner', q[close], lay, F['mids'], F['jpar'], F['jperp'], F['lay_height'], const, b6, F['t'])
        sd['state'], sd['ribbon_patch'] = 'ribbon', pk
        sides.append(sd)
        taken.add(pk)
    state = next((st for st in STATES if any(s['state'] == st for s in sides)), 'compact')
    # without jumps nothing is measured, so the rim is called neither split nor compact
    compact_runs, partition = (_rim_partition(pts, box, const, sides, [(F['n'], F['mids']) for F in fam.values()])
                               if n_rim else ([], None))
    return dict(kind='perfect', compact_runs=compact_runs, rim_partition=partition, status='ok' if n_rim else 'no_jumps', state='dissociated' if state == 'ribbon' else state,
                burgers=[int(x) for x in np.rint(b6 / 3.0)], n_rim_bonds=n_rim, sides=sides, junctions=[],
                fault_content_total=float(sum(s['fault_content'] for s in sides)),
                remainder=dict(n_strips=rest_n, fault_content_total=float(rest_total), largest=float(rest_max)),
                units=dict(site_area=site_area, row_spacing=const['row'], transverse_step=e, half_burgers=half_b))


def _join_rim_fragments(cascade, faults, raw, box, const, owned_roles=('frank_rim', 'ribbon'), role='rim_fragment'):
    """Accepted free patches that are pieces of a loop's own rim fault (in place).

    The patch stream can cut one fault strip into several patches; a piece that lies beyond
    the touch distance of the contour is left 'free_loop', and its outline would then count as
    a Shockley loop of its own. A free patch is a piece of a rim or ribbon patch of a loop when
    it lies on the same {111} plane and the same layer pair (median heights within half a layer
    spacing), carries the same fault (its jump equals the other's up to a lattice vector, with
    the same sense for the same plane normal) and touches it (bond midpoints within one step,
    STEP_LINK nn, of each other); pieces of pieces are followed. Such a patch gets role
    'rim_fragment' (the stream's role kept as 'stream_role'), ``fragment_of`` and the parent of
    the patch it joins; its Shockley loop becomes a composite child (role 'rim_fragment') and
    stays selectable as evidence. With ``owned_roles`` ('tetrahedron_face',) and ``role``
    'tetrahedron_face' the same rule joins pieces of the faces of a closed tetrahedron to it.
    Returns the list of joins."""
    from .fcc_fault_structures import _congruent
    nn, d111 = const['nn'], const['d111']
    link = (STEP_LINK + LATTICE_SLACK) * nn

    def bonds(f):
        U = np.asarray(raw[f['patch_index']].get('units') or [], float)
        return U[:, 4:7] if len(U) else np.empty((0, 3))
    usable = lambda f: f.get('patch_index') is not None and f['patch_index'] < len(raw) and len(bonds(f))
    owned = [f for f in faults if f.get('role') in owned_roles and usable(f)]
    free = [f for f in faults if f.get('role') == 'free_loop' and usable(f)]
    joins, grown = [], True
    while grown and free and owned:
        grown = False
        for f in list(free):
            pf, vf = np.asarray(f['plane'], int), np.asarray(f['variant'], int)
            M = bonds(f)
            for g in owned:
                pg = np.asarray(g['plane'], int)
                if not ((pf == pg).all() or (pf == -pg).all()):
                    continue
                sense = 1 if (pf == pg).all() else -1
                if not any((w == sense * vf).all() for w in _congruent(pg, np.asarray(g['variant'], int))):
                    continue
                N = bonds(g)
                ref = N[0]
                Mf, Ng = ref + _mi(M - ref, box), ref + _mi(N - ref, box)
                n = pg / np.sqrt(3.0)
                if abs(float(np.median(Mf @ n) - np.median(Ng @ n))) > 0.5 * d111:
                    continue
                d = float(np.linalg.norm(Mf[:, None, :] - Ng[None, :, :], axis=2).min())
                if d > link:
                    continue
                f.setdefault('stream_role', f['role'])
                f.update(role=role, fragment_of=int(g['patch_index']), parent=g.get('parent'), fragment_contact=d)
                if g.get('tetrahedron') is not None:
                    f['tetrahedron'] = g['tetrahedron']
                joins.append(dict(patch=int(f['patch_index']), fragment_of=int(g['patch_index']), contact=d))
                owned.append(f)
                free.remove(f)
                grown = True
                break
    joined = {j['patch']: j for j in joins}
    for lp in (cascade.get('loops') or {}).get('shockley') or []:
        k = (lp.get('fault') or {}).get('patch_index')
        if k in joined and not lp.get('composite_child'):
            f = next(f for f in faults if f.get('patch_index') == k)
            parent = f.get('parent') or {}
            lp['composite_child'] = dict(parent_cluster=parent.get('cid'), parent_loop_index=parent.get('loop_index'),
                                         role=role, fragment_of=joined[k]['fragment_of'])
            if f.get('tetrahedron') is not None:
                lp['composite_child'].update(tetrahedron=f['tetrahedron'], parent_composite=f"tetrahedron:{f['tetrahedron']}")
    return joins


# A modelled tetrahedron edge is near a measured line where a line measured in the same frame, with
# the same Burgers vector up to sign, lies within this many nearest-neighbour distances of it. A reading,
# not a gate: the edge keeps its state and its full length (reviewer, 3 Dec: on 081-cu-50-4 the three
# unsupported upper edges have matching circuits and a half-supported base edge a different one).
# Benchmark tetrahedra read: three-face base edges 0.00-0.09, upper 0.64-0.89; loop-route base
# 0.59-1.00, upper 0.00 (the loop route builds no meeting line between its faces).
EDGE_SUPPORT_NN = 1.0


def _edge_support(junctions, box, const, step=0.2):
    """Per modelled tetrahedron edge: the share of its length that measured lines of the same vector
    cover (``supported_fraction``, ``supported_length``, ``support``: the covering records).

    Measured lines are the meeting lines between fault sheets (their resolved stretch) and the
    stair-rods read on split Frank edges (their bond extent), including those kept only as evidence
    inside a closed tetrahedron. Zero means no qualifying line in this stage's pool (a loop route
    has no meeting line between its faces), not that the atoms show none. Changes no state."""
    reach = EDGE_SUPPORT_NN * const['nn']
    measured = []
    for q, j in enumerate(junctions):
        # meeting records get their 'kind' only when the summary is written: a record without one is a meeting
        if j.get('kind', 'meeting') == 'meeting' and j.get('resolved_points') is not None:
            pts = j['resolved_points']
        elif j.get('kind') == 'frank_edge' and (j.get('bond_extent') or {}).get('points') is not None:
            pts = j['bond_extent']['points']
        else:
            continue
        if j.get('burgers_a6') is None:
            continue
        measured.append((q, np.asarray(j['burgers_a6'], int), np.asarray(pts, float).reshape(-1, 3)))
    for j in junctions:
        if j.get('kind') != 'tetrahedron_edge' or j.get('points') is None:
            continue
        p0, p1 = np.asarray(j['points'], float)
        n = max(2, int(np.ceil(np.linalg.norm(p1 - p0) / step)) + 1)
        S = p0 + np.outer(np.linspace(0.0, 1.0, n), p1 - p0)
        b = np.asarray(j['burgers_a6'], int)
        covered, used = np.zeros(n, bool), []
        for q, bq, P in measured:
            if not (np.array_equal(bq, b) or np.array_equal(bq, -b)):
                continue
            P = p0 + _mi(P - p0, box)
            near = _seg_dist(S, P[:-1], P[1:]) <= reach if len(P) > 1 else np.linalg.norm(S - P[0], axis=1) <= reach
            if near.any():
                covered |= near
                used.append(q)
        j['supported_fraction'] = float(covered.mean())
        j['supported_length'] = float(covered.mean() * j['length'])
        j['support'] = used


def _const(a):
    return dict(a=a, nn=float(a / np.sqrt(2.0)), d111=float(a / np.sqrt(3.0)), e=float(a / (2.0 * np.sqrt(6.0))),
                bp=float(a / np.sqrt(6.0)), half_b=float(a / (2.0 * np.sqrt(2.0))),
                site_area=float(np.sqrt(3.0) * a * a / 4.0), row=float(a * np.sqrt(6.0) / 4.0))


def _patch_entry(k, patch, units):
    """A stream patch as it enters the junction and tetrahedron searches."""
    return (('patch', int(k)), 0, dict(plane=[int(x) for x in patch['plane']], state='patch', _P=units[:, 4:7],
                                       _jt=units[:, 2], _J6=np.asarray(patch['variant'], int)), np.zeros(3))


def closed_from_patches(cascade):
    """Closed tetrahedra read from the fault patches alone, and the patches that are their faces.

    A patch within reach of a perfect loop's rim is otherwise read as that rim's ribbon, and a tetrahedron
    beside a loop would keep or lose its faces with the course of the contour. Four measured faces that close
    are stronger evidence than a distance, so they are looked for first. Returns (records, patch indices)."""
    from .fcc_fault_structures import is_covered, on_faces, plane_face_structures, same_object, three_face_structures
    raw = cascade.get('fault_patches') or []
    const = _const(float(cascade['lat_param']))
    box = np.asarray(cascade.get('box', [0, 0, 0]), float)
    entries = []
    for k, patch in enumerate(raw):
        units = np.asarray(patch.get('units') or [], float)
        if len(units) and patch.get('variant') is not None:
            entries.append(_patch_entry(k, patch, units))
    if len(entries) < 3:
        return [], set()
    coords = cascade.get('coords')
    structures = three_face_structures(_junctions(entries, const, box), entries, const, box, coords)
    found = [st for st in structures if st['closure']['state'] == 'closed'
             and is_covered(st['closure']['vertices'], entries, const, box)]
    taken = {(tuple(k), 0) for st in found for k in st['sheets']}
    found += plane_face_structures(entries, taken, coords, const, box)
    structures, faces = [], set()
    for st in found:
        if same_object(st['closure']['vertices'], [q['closure']['vertices'] for q in structures], box):
            continue
        structures.append(st)
        st['lines'] = None
        faces |= {int(k[1]) for k in st['sheets']} | set(st['closure']['base']['patches'])
        faces |= {key[1] for key, _, sd, _ in entries if on_faces(sd['_P'], st['closure']['vertices'], const, box).mean() >= 0.5}
    return structures, faces


def attach_rim_fault_content(cascade, touch_nn=TOUCH_NN):
    """Measure the fault content of the sides of perfect and Frank loops (in place).

    Adds ``loop['glide_sides']`` (kind 'perfect': two sides per {111} family
    containing b; kind 'frank': two per inclined {111}, either loop sign; each
    with fault content, length, equivalent width, jump fractions, partial vectors
    and a state), ``cascade['rim_junctions']`` (lines where two fault strips on
    intersecting planes meet, with their vector; the stair-rod left on each split
    Frank edge; the six edges of each closed tetrahedron) and
    ``cascade['rim_fault_content']`` (counts). A vacancy sheet too small for the
    Frank jump measurement becomes a Frank loop when its rim is split on all
    three inclined planes (``_rim_split_frank``). Every vacancy Frank loop also gets
    ``glide_sides['tetrahedron']`` (see ``_tetrahedron``); three free fault sheets
    that resolved 1/6<110> lines join around one apex are listed in
    ``cascade['fault_structures']`` (kind 'three_face', see
    ``savi.fcc_fault_structures``: the fourth face is predicted, not measured, and
    the object is not a closed tetrahedron); a closed one is listed
    in ``cascade['fault_tetrahedra']``, its loop record is marked
    (``loop['tetrahedron']``, ``loop['faulted_object']``) and the stream patches
    on its faces get role 'tetrahedron_face', because such an object has no Frank
    and no Shockley line. Returns the summary. Needs AnuVikar's ``fault_jumps``;
    without it nothing is added.
    """
    summ = dict(n_loops=0, n_sides=0, ribbon=0, spread=0, compact=0, fault_content_total=0.0)
    if str(cascade.get('structure', '')).lower() != 'fcc' or 'fault_jumps' not in cascade:
        return summ
    a = float(cascade['lat_param'])
    box = np.asarray(cascade.get('box', [0, 0, 0]), float)
    FJ = np.asarray(cascade.get('fault_jumps') or [], float).reshape(-1, 9)
    # The jump stream is an unordered set of directed bonds. One order, read from the lattice
    # position of each bond and not from the last bits of its coordinates, keeps reductions and
    # choices between equals (two components of one size) the same for the same field.
    FJ = FJ[_site_order(FJ[:, :3], a, FJ[:, 3:])]
    const = _const(a)
    touch = touch_nn * const['nn']
    faults = cascade.get('shockley_faults') or []
    raw = cascade.get('fault_patches') or []
    # start from the stream's own roles (this stage may have run on this cascade before)
    for f in faults:
        if 'stream_role' in f:
            f['role'] = f.pop('stream_role')
        for k in ('tetrahedron', 'fragment_of', 'fragment_contact'):
            f.pop(k, None)
    for lst in (cascade.get('loops') or {}).values():
        for lp in lst or []:
            if (lp.get('composite_child') or {}).get('role') in ('tetrahedron_face', 'rim_fragment'):
                lp.pop('composite_child')
            lp.pop('tetrahedron', None)
            lp.pop('faulted_object', None)
            if 'tetrahedron_faces' in lp:
                lp.setdefault('frank_rim', []).extend(lp.pop('tetrahedron_faces'))
    split_sheets = _rim_split_frank(cascade, FJ, box, const, touch)
    if split_sheets:
        cascade['rim_split_frank'] = split_sheets
    else:
        cascade.pop('rim_split_frank', None)
    reassign_frank_layer(cascade)
    fragments = _join_rim_fragments(cascade, faults, raw, box, const)
    cascade.pop('fault_tetrahedra', None)
    loops = [('perfect',) + x for x in _perfect_loops(cascade)] + [('frank',) + x for x in _frank_loops(cascade)]
    # a bond belongs to the loop whose contour is nearest, within touch
    if len(FJ) and loops:
        D = np.stack([_seg_dist(_contour_centre(pts) + _mi(FJ[:, :3] - _contour_centre(pts), box), pts, np.roll(pts, -1, axis=0))
                      for _, _, _, _, _, pts in loops], axis=1)
        # the faces of a closed tetrahedron belong to no perfect loop
        faces = [np.asarray(raw[k]['units'], float)[:, 4:7] for k in sorted(closed_from_patches(cascade)[1])]
        if faces:
            P = np.vstack(faces)
            on_face = np.array([np.linalg.norm(_mi(P - m, box), axis=1).min() < 1e-6 for m in FJ[:, :3]])
            D[np.ix_(on_face, [kind == 'perfect' for kind, *_ in loops])] = np.inf
        owner = D.argmin(1)
        within = D.min(1) <= touch
    tetrahedra, closed = [], {}
    for q, (kind, cid, i, lp, b6, pts) in enumerate(loops):
        near = (within & (owner == q)) if len(FJ) else np.zeros(0, bool)
        b6 = np.asarray(b6, float)
        if kind == 'perfect':
            rec = _loop_sides(lp, b6, pts, FJ, box, const, near, raw)
        else:
            mine = [f for f in faults if f.get('role') == 'frank_rim' and
                    (f.get('parent') or {}).get('cid') == str(cid) and (f.get('parent') or {}).get('loop_index') == i]
            rec = _frank_sides(lp, b6, pts, FJ, box, const, near, mine)
            if str(lp.get('loop_type')) == 'vacancy' and len(FJ):
                tet = _tetrahedron(lp, b6, pts, FJ, box, const, rec['sides'])
                rec['tetrahedron'] = tet
                if tet['state'] == 'closed':
                    closed[(str(cid), int(i))] = len(tetrahedra)
                    tetrahedra.append(dict(tet, cluster=str(cid), loop_index=int(i),
                                           base_plane=[int(x) for x in np.rint(b6 / 2.0)]))
                    # the loop's own vacancies can be fewer than those inside its tetrahedron: both are
                    # recorded, with their sources (a reading; reviewer, 3 Dec)
                    rows = cascade.get('coords')
                    V = (np.asarray([r[:3] for r in rows if r[3] == 0], float).reshape(-1, 3)
                         if rows is not None and len(rows) else np.zeros((0, 3)))
                    verts = np.asarray(tet['vertices'], float)
                    inside = (int(_inside_tetrahedron(verts.mean(0) + _mi(V - verts.mean(0), box), verts,
                                                      0.5 * const['d111']).sum()) if len(V) else 0)
                    tetrahedra[-1].update(vacancies_source='loop', vacancies_in_tetrahedron=inside,
                                          vacancy_ratio_bounded=float(inside / tet['vacancies_by_construction'])
                                          if tet['vacancies_by_construction'] else None)
                    lp['tetrahedron'] = closed[(str(cid), int(i))]
                    lp['faulted_object'] = 'stacking_fault_tetrahedron'
        lp['glide_sides'] = rec
    # stream patches inside a closed tetrahedron are its faces, not rims or loops of their own
    face_patch = {}
    for (cid, i), t in closed.items():
        V = np.asarray(tetrahedra[t]['vertices'], float)
        for f in faults:
            k = f.get('patch_index')
            if f.get('role') not in ('frank_rim', 'free_loop', 'rim_fragment') or k is None or k >= len(raw):
                continue
            U = np.asarray(raw[k].get('units') or [], float)
            if not len(U):
                continue
            P = V.mean(0) + _mi(U[:, 4:7] - V.mean(0), box)
            # on a face's layer pair or the next one out: a tetrahedron that holds more vacancies
            # than its edge gives by construction carries the rest as a step on a face
            if _inside_tetrahedron(P, V, 1.5 * const['d111']).mean() >= 0.5:
                face_patch[int(k)] = (cid, i, t)
                if _inside_tetrahedron(P, V, 0.5 * const['d111']).mean() < 0.5:
                    tetrahedra[t].setdefault('step_patches', []).append(int(k))
    for f in faults:
        if f.get('patch_index') in face_patch:
            f.setdefault('stream_role', f['role'])
            f['role'], f['tetrahedron'] = 'tetrahedron_face', face_patch[f['patch_index']][2]
    fragments += _join_rim_fragments(cascade, faults, raw, box, const, ('tetrahedron_face',), 'tetrahedron_face')
    for lp in (cascade.get('loops') or {}).get('shockley') or []:
        k = (lp.get('fault') or {}).get('patch_index')
        if k in face_patch:
            cid, i, t = face_patch[k]
            lp['composite_child'] = dict(parent_cluster=cid, parent_loop_index=i, role='tetrahedron_face')
    for kind, cid, i, lp, b6, pts in loops:
        # the loop's own list of rim patches: those that are faces move to 'tetrahedron_faces'
        if (str(cid), int(i)) in closed and lp.get('frank_rim'):
            faces = [r for r in lp['frank_rim'] if r.get('patch_index') in face_patch]
            rest = [r for r in lp['frank_rim'] if r.get('patch_index') not in face_patch]
            for r in faces:
                r['role'] = 'tetrahedron_face'
            if faces:
                lp['tetrahedron_faces'] = faces
            if rest:
                lp['frank_rim'] = rest
            else:
                lp.pop('frank_rim')
    entries = []
    for kind, cid, i, lp, b6, pts in loops:
        if (str(cid), int(i)) in closed:
            continue
        for k, side in enumerate(lp['glide_sides']['sides']):
            components = side.pop('_strips', None)
            for component in components or [side]:
                entries.append(((str(cid), int(i)), k, component, b6 if kind == 'perfect' else np.zeros(3)))
            if components:
                side['junction_strips'] = [{key: value for key, value in sd.items() if not key.startswith('_')}
                                          for sd in components]
    # free fault patches of the stream (no parent loop) can meet each other or a side
    for f in faults:
        k = f.get('patch_index')
        if f.get('role') != 'free_loop' or k is None or k >= len(raw):
            continue
        U = np.asarray(raw[k].get('units') or [], float)
        if not len(U):
            continue
        entries.append(_patch_entry(k, f, U))
    # fault strips of the raw jumps that no loop side and no stream patch holds; a jump inside a
    # loop is known only up to that loop's b, so a strip takes the b of the loop whose contour is nearest
    # Free: every bond that no side holds. Near a contour that leaves the bonds between the two ends
    # of a loop (the waist of two loops read as one); a strip there must pass the clean-bond test,
    # which a ribbon read on the loop's other glide plane does not (its jump has a full normal part
    # there). Bonds in a Frank loop's own layer stay out: they carry the Frank fault itself.
    free = np.ones(len(FJ), bool)
    if len(FJ) and loops:
        M0 = FJ[:, :3]
        for kind, cid, i, lp, b6, pts in loops:
            for sd in lp['glide_sides']['sides']:
                P = sd.get('_P')
                if P is None or not len(P):
                    continue
                d = np.linalg.norm(_mi(M0[:, None, :] - np.asarray(P, float)[None], box), axis=2).min(1)
                free &= d > 1e-6
            if kind == 'frank':
                c0 = _contour_centre(pts)
                near_c = _seg_dist(c0 + _mi(M0 - c0, box), pts, np.roll(pts, -1, axis=0)) <= touch
                free &= ~(near_c & ~outside_frank_layers(M0, c0, b6, a, box))
    strips = _free_strips(FJ, box, const, free, raw)
    for m, sp in enumerate(strips):
        b_near, d_near = np.zeros(3), np.inf
        for q, (kind, cid, i, lp, b6, pts) in enumerate(loops):
            if kind != 'perfect':
                continue
            c0 = _contour_centre(pts)
            d = float(np.linalg.norm(_mi(np.asarray(sp['centroid']) - c0, box)))
            if d <= float(np.linalg.norm(pts - c0, axis=1).max()) + touch and d < d_near:
                b_near, d_near = np.asarray(b6, float), d
        sp['inside_loop'] = bool(np.isfinite(d_near))
        # a strip on a face of a closed tetrahedron is that face; its edges are already listed
        for (cid, i), t in closed.items():
            V = np.asarray(tetrahedra[t]['vertices'], float)
            if _inside_tetrahedron(V.mean(0) + _mi(sp['_P'] - V.mean(0), box), V, 1.5 * const['d111']).mean() >= 0.5:
                sp.update(state='tetrahedron_face', tetrahedron=t)
        if sp['state'] == 'strip':
            entries.append((('strip', m), 0, sp, b_near))
    junctions = _junctions(entries, const, box)
    for kind, cid, i, lp, b6, pts in loops:
        if kind != 'frank':
            continue
        key = (str(cid), int(i))
        lines = _frank_lines(pts, box, const, b6, lp['glide_sides']['sides'])
        if key in closed:
            # the six edges of a closed tetrahedron, from its measured faces
            for e in tetrahedra[closed[key]]['edges']:
                p0, p1 = np.asarray(e['points'], float)
                junctions.append(dict(kind='tetrahedron_edge', loops=[key], sides=[], n_strips=2,
                                      line_direction=[int(x) for x in np.rint(_canonical(p1 - p0) / np.linalg.norm(p1 - p0) * np.sqrt(2.0))],
                                      burgers_a6=e['burgers_a6'], type=e['type'], length=e['length'], points=e['points'],
                                      position=(0.5 * (p0 + p1)).tolist(), state='junction', edge=e['kind']))
            lp['glide_sides']['frank_lines_evidence'] = lines
        else:
            lp['glide_sides']['frank_lines'] = lines
        # the stair-rod left on a split Frank edge: b_F = stair-rod + Shockley
        for rod in (lines or {}).get('stair_rods', []):
            sd = lp['glide_sides']['sides'][rod['side']]
            ends = np.asarray([rod['points'][0], rod['points'][-1]], float)
            junctions.append(dict(kind='frank_edge', loops=[key],
                                  sides=[dict(loop=key, side=rod['side'], plane=sd['plane'], state=sd['state'],
                                              n_bonds=sd['n_bonds'], corner_fault_content=sd['fault_content'])],
                                  n_strips=1, line_direction=rod['line_direction'],
                                  burgers_a6=sd['stair_rod_a6'], type='1/6<110>',
                                  points=ends.tolist(), rim_points=rod['points'], bond_extent=rod['bond_extent'],
                                  extent_source='rim_cells_of_clean_bonds',
                                  length=rod['length'], position=ends.mean(0).tolist(),
                                  state='junction'))
            if key in closed:
                # read as evidence for the tetrahedron's edges; its edge is counted instead
                junctions[-1]['within_tetrahedron'] = closed[key]
    from .fcc_rim_registry import qualify, support
    junctions = qualify(cascade, loops, junctions, box, a)
    # a second reading of the lines named from the jumps; it adds a note and changes no name
    stacking_support = support(cascade, loops, junctions, box, a)
    # Fit the three measured faces and project their common edges to the predicted base.
    from .fcc_fault_structures import same_object, three_face_structures
    structures = three_face_structures(junctions, entries, const, box, cascade.get('coords'))
    sheets = lambda st: {tuple(k) for k in st['sheets']}
    corners = lambda records: [st['closure']['vertices'] for st in records if st['closure']['state'] == 'closed']
    # a closed tetrahedron of the patches stands, whatever a loop beside it adds to the junctions
    first = [st for st in closed_from_patches(cascade)[0]
             if not same_object(st['closure']['vertices'], [t['vertices'] for t in tetrahedra] + corners(structures), box)]
    structures = [st for st in structures if st['closure']['state'] == 'closed'
                  or not any(sheets(st) & sheets(q) for q in first)] + first
    # faces read in pieces: the patches not already in a structure (nor its measured base)
    from .fcc_fault_structures import plane_face_structures
    taken = {(tuple(k), 0) for st in structures for k in st['sheets']}
    taken |= {(('patch', int(k)), 0) for st in structures for k in ((st.get('closure') or {}).get('base') or {}).get('patches', [])}
    structures += plane_face_structures(entries, taken, cascade.get('coords'), const, box)
    # a three-face structure with a measured base is a closed tetrahedron: its faces carry no
    # Shockley line, and its base edges are stair-rods like its apex edges (fcc_fault_structures)
    shockley_loops = (cascade.get('loops') or {}).get('shockley') or []
    bases = []
    # one vacancy sheet closes into one tetrahedron: of two records whose bases are the same sheet
    # (one apex either side of it), the one with more fault bonds is kept. The same sheet is a
    # shared footprint: half or more of the smaller base's vacancy sites shared (within a quarter
    # of a nearest-neighbour distance), or a base patch shared; two bases that are only near each
    # other are two objects.

    def shared_base(b1, b2):
        if set(b1.get('patches') or []) & set(b2.get('patches') or []):
            return True
        A, B = np.asarray(b1.get('site_positions') or [], float), np.asarray(b2.get('site_positions') or [], float)
        if not len(A) or not len(B):
            return False
        d = np.linalg.norm(_mi(A[:, None, :] - B[None, :, :], box), axis=2)
        return int((d.min(1) <= 0.25 * const['nn']).sum()) * 2 >= min(len(A), len(B))
    for m in sorted(range(len(structures)), key=lambda q: -structures[q].get('fault_bonds', 0)):
        st = structures[m]
        cl = st.get('closure') or {}
        if cl.get('state') != 'closed':
            continue
        axis = np.asarray(st['axis'], float) / np.sqrt(3.0)
        foot = np.asarray(st['apex'], float) + cl['base']['height_layers'] * const['d111'] * axis
        same = next((t for t, f, ax in bases if abs(abs(float(ax @ axis)) - 1.0) < 1e-6
                     and shared_base(cl['base'], tetrahedra[t]['base'])), None)
        face_patches = [int(k[1]) for k in st['sheets'] if k[0] == 'patch'] + list(cl['base']['patches'])
        if same is not None:
            cl.update(state='same_object', same_as_tetrahedron=same)
            t = same
            tetrahedra[t]['face_patches'] = sorted(set(tetrahedra[t]['face_patches']) | set(face_patches))
            tetrahedra[t].setdefault('same_object_structures', []).append(m)
        else:
            t = len(tetrahedra)
            bases.append((t, foot, axis))
            tetrahedra.append(dict(state='closed', source=st.get('kind', 'three_face'), structure=m, apex=st['apex'], vertices=cl['vertices'],
                                   edges=cl['edges'], edge_length=cl['edge_length'], edge_atoms=cl['edge_length'] / const['nn'],
                                   vacancies=st.get('vacancies'), base=cl['base'], frank_a6=cl['frank_a6'],
                                   face_patches=face_patches))
        st['tetrahedron'] = t
        for f in faults:
            if f.get('patch_index') in face_patches and f.get('role') == 'free_loop':
                f.setdefault('stream_role', f['role'])
                f['role'], f['tetrahedron'] = 'tetrahedron_face', t
        for lp in shockley_loops:
            if (lp.get('fault') or {}).get('patch_index') in face_patches and not lp.get('composite_child'):
                lp['composite_child'] = dict(parent_cluster=None, parent_loop_index=None, role='tetrahedron_face',
                                             tetrahedron=t, parent_composite=f'tetrahedron:{t}')
        joined = _join_rim_fragments(cascade, faults, raw, box, const, ('tetrahedron_face',), 'tetrahedron_face')
        fragments += joined
        tetrahedra[t]['face_patches'] = sorted(set(tetrahedra[t]['face_patches']) | {j['patch'] for j in joined})
        # each physical edge is counted once, as the edge of the tetrahedron: the resolved lines
        # between its faces are stretches of its edges, kept as evidence and not counted again
        faces = {('patch', k) for k in tetrahedra[t]['face_patches']}
        for j in junctions:
            if j.get('kind', 'meeting') == 'meeting' and len(j.get('sides') or []) == 2 and \
                    all(tuple(sd['loop']) in faces for sd in j['sides']):
                j['within_tetrahedron'] = t
        for e in (cl['edges'] if same is None else []):
            p0, p1 = np.asarray(e['points'], float)
            junctions.append(dict(kind='tetrahedron_edge', loops=[], sides=[], n_strips=2,
                                  line_direction=[int(x) for x in np.rint(_canonical(p1 - p0) / np.linalg.norm(p1 - p0) * np.sqrt(2.0))],
                                  burgers_a6=e['burgers_a6'], type=e['type'], length=e['length'], points=e['points'],
                                  position=(0.5 * (p0 + p1)).tolist(), state='junction', edge=e['kind'], structure=m))
    _edge_support(junctions, box, const)
    for kind, cid, i, lp, b6, pts in loops:
        rec = lp['glide_sides']
        key = (str(cid), int(i))
        rec['junctions'] = [q for q, j in enumerate(junctions) if key in j['loops']]
        for sd in rec['sides']:
            if '_P' in sd:
                sd['jump_samples'] = np.column_stack((sd['_P'], np.abs(sd['_jt']))).tolist()
            else:
                sd['jump_samples'] = []
            for k in ('_P', '_jt', '_J6', '_strips', '_E', '_Ea', '_rows'):
                sd.pop(k, None)
        if key in closed:
            # the faces are in the tetrahedron record; a closed tetrahedron has no rim to have sides
            rec.update(kind='tetrahedron', state='closed', sides_before=rec['sides'], sides=[])
        if rec.get('compact_runs'):
            compact = summ.setdefault('compact_rim', dict(segments=0, length=0.0))
            compact['segments'] += len(rec['compact_runs'])
            compact['length'] += float(sum(r['length'] for r in rec['compact_runs']))
        summ['n_loops'] += 1
        summ['n_sides'] += len(rec['sides'])
        summ['fault_content_total'] += rec['fault_content_total']
        for sd in rec['sides']:
            summ[sd['state']] += 1
    # 'junctions' and 'junction_length' are the locally resolved lines only; a family inferred
    # from summed jumps and a provisional vector are counted apart and have no length as lines
    summ['junctions'] = {}
    other = dict(inferred={}, provisional={})
    spans = {}
    for j in junctions:
        j.setdefault('kind', 'meeting')
        if j.get('within_tetrahedron') is not None:
            continue
        if j['state'] == 'junction':
            summ['junctions'][j['type']] = summ['junctions'].get(j['type'], 0) + 1
            # records of several strip pairs on one line overlap: each stretch of a line counts once
            key = (j['type'], j.get('line') if j['kind'] == 'meeting' else ('own', id(j)))
            axis = np.asarray(j['line_direction'], float)
            axis /= np.linalg.norm(axis)
            ref = spans.setdefault(key, dict(ref=np.asarray(j['position'], float), spans=[]))
            if j.get('resolved_points') is not None:
                ref['spans'].append(tuple(sorted(float(_mi(np.asarray(q, float) - ref['ref'], box) @ axis)
                                                 for q in j['resolved_points'])))
            elif j.get('local_support') == 'stacking_registry':
                # Station cells give estimated intervals. Union them with other
                # records on the same physical line, preserving unsupported gaps.
                for span in j['stacking_support'].get('estimated_spans', []):
                    ref['spans'].append(tuple(sorted(float(_mi(np.asarray(q) - ref['ref'], box) @ axis)
                                                     for q in span['points'])))
            else:
                t = float(_mi(np.asarray(j['position'], float) - ref['ref'], box) @ axis)
                ref['spans'].append((t - 0.5 * j['length'], t + 0.5 * j['length']))
        elif j['state'] in other:
            other[j['state']][j['type']] = other[j['state']].get(j['type'], 0) + 1
    summ['junction_length'] = {}
    for (kind, _), rec in spans.items():
        total, end = 0.0, -np.inf
        for lo, hi in sorted(rec['spans']):
            total += max(hi - max(lo, end), 0.0)
            end = max(end, hi)
        summ['junction_length'][kind] = summ['junction_length'].get(kind, 0.0) + total
    for state, counts in other.items():
        if counts:
            summ[state + '_junctions'] = counts
    # the edges of closed tetrahedra: model length (all of it, also in 'junction_length'), the part of
    # it near measured lines of the same vector, and the rest
    tet_edges = {}
    for j in junctions:
        if j['kind'] == 'tetrahedron_edge' and j.get('within_tetrahedron') is None:
            row = tet_edges.setdefault(j['type'], dict(edges=0, model_length=0.0, near_measured_length=0.0, remainder=0.0))
            row['edges'] += 1
            row['model_length'] += float(j['length'])
            row['near_measured_length'] += float(j.get('supported_length', 0.0))
            row['remainder'] += float(j['length']) - float(j.get('supported_length', 0.0))
    if tetrahedra:
        summ['tetrahedron_edges'] = tet_edges
    if stacking_support:
        summ['stacking_support'] = stacking_support
    summ['tetrahedra'] = len(tetrahedra)
    summ['rim_fragments'] = len(fragments)
    summ['three_face_structures'] = len(structures)
    summ['free_strips'] = len(strips)
    for sp in strips:
        for k in ('_P', '_jt', '_J6', '_strips', '_E', '_Ea', '_rows'):
            sp.pop(k, None)
    if strips:
        cascade['free_fault_strips'] = strips
    else:
        cascade.pop('free_fault_strips', None)
    if tetrahedra:
        cascade['fault_tetrahedra'] = tetrahedra
    if structures:
        cascade['fault_structures'] = structures
    else:
        cascade.pop('fault_structures', None)
    cascade['rim_junctions'] = junctions
    cascade['rim_fault_content'] = summ
    return summ
