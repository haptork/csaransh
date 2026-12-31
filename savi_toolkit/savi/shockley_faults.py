"""FCC Shockley faults from AnuVikar's fault-patch stream (partial mode only).

AnuVikar (``fault_patch_stream``) reports accepted patches: units of two
displaced atoms that are nearest neighbours across one {111} layer pair and
differ by one in-plane 1/6<112>, connected in-plane, same signed variant.
Each patch is a stacking-fault area on that layer pair with a definite
Shockley displacement; its rim is a Shockley partial with b = the variant.

Relation to the perfect loops found by SAVI, from structure only: a patch
whose units come within ``touch`` of the contour of a perfect 1/2<110> loop,
whose plane contains that loop's b and whose variant is one of the two
Shockley partials of +-b on that plane, is a dissociation ribbon of the loop
(attached to it, not counted as a loop). A patch at the contour of a Frank
loop (b = 1/3<111>) on an inclined {111} whose variant v leaves a stair-rod
(+-b - v = 1/6<110>) is that loop's rim ('frank_rim', attached, not counted),
provided it lies outside the loop's own fault layer: the displacement of a Frank
fault, seen on an inclined plane, points along that same Shockley direction, so
a patch made of bonds that touch the missing or inserted layer is the Frank
fault itself and no glide on the inclined plane ('frank_layer', attached, not
counted; see ``reassign_frank_layer``).
Any other patch is a free Shockley fault loop, in ``cascade['loops']['shockley']``.
"""
from __future__ import annotations

import itertools
import logging

import numpy as np

from .contour_geometry import one_image

logger = logging.getLogger(__name__)

N111 = np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]], int)
V112 = np.array(sorted({tuple(np.array(p) * np.array(s))
                        for p in set(itertools.permutations((1, 1, 2)))
                        for s in itertools.product((1, -1), repeat=3)}), int)   # a/6 units
SHOCKLEY = '1/6<112>'
LOOP_KEY = 'shockley'
TOUCH_NN = 2.0          # ribbon contact: unit midpoint within 2 nn of the loop contour
# Bonds whose midpoint is nearer than this (in {111} layer spacings) to the plane of a Frank loop
# touch its missing or inserted layer: midpoints sit at 0 and 0.5 spacings there, at 1 and more outside.
FRANK_ZONE = 0.75


def shockley_partials(b6, n):
    """The two Shockley partials (a/6 units) of b6 (a/6 units, a <330>) on plane
    n (integer {111}); empty if n does not contain b."""
    b6, n = np.asarray(b6, int), np.asarray(n, int)
    if b6 @ n != 0:
        return []
    inpl = {tuple(v) for v in V112 if v @ n == 0}
    return [tuple(v) for v in V112 if tuple(v) in inpl and tuple(b6 - v) in inpl]


def _family(v):
    return '<' + ''.join(str(x) for x in sorted(np.abs(np.asarray(v, int)))) + '>'


def _mi(d, box):
    box = np.asarray(box, float)
    return d - box * np.round(d / np.where(box > 0, box, 1.0)) * (box > 0)


# Lengths the fault rules compare (rows from a line, neighbour shells of bond midpoints, steps
# along <110>) take discrete values on the lattice, and several rule bounds sit exactly on one of
# them. Such a bound is met with a slack of LATTICE_SLACK nearest-neighbour distances: far below
# the spacing of those values (the closest two shells are 0.08 nn apart), far above rounding in a
# coordinate, and above the difference between the nominal lattice parameter and the one the cell
# has (parts per million, over a few neighbour distances). Equality then counts as met in every
# frame alike, as in exact arithmetic on the ideal lattice, and no last bit decides a record.
LATTICE_SLACK = 1.0e-3


def _site_order(points, a, rest=None):
    """Order of rows by position read on a grid of a/8, then by the columns of ``rest``.

    Bond midpoints lie on a grid of a/4, so the last bits of a coordinate cannot change this
    order, and choices between equals that follow the order of the bonds stay the same."""
    points = np.asarray(points, float).reshape(-1, 3)
    if not len(points):
        return np.zeros(0, int)
    grid = np.rint(points / (a / 8.0))
    keys = [points[:, 2], points[:, 1], points[:, 0]]
    if rest is not None:
        rest = np.asarray(rest, float).reshape(len(points), -1)
        keys += [rest[:, k] for k in range(rest.shape[1] - 1, -1, -1)]
    return np.lexsort(tuple(keys + [grid[:, 2], grid[:, 1], grid[:, 0]]))


def _unwrap_sheet(points, box):
    """Put a compact fault sheet in the periodic image of its first bond midpoint."""
    # Shift by whole cells so already contiguous coordinates retain their precision.
    box = np.asarray(box, float)
    periods = np.where(box > 0, box, np.inf)
    return points - box * np.rint((points - points[0]) / periods)


def _seg_dist(P, A, B):
    """Distance of points P (m,3) to the segments A[i]-B[i]; returns (m,) min."""
    AB = B - A
    L2 = np.maximum((AB * AB).sum(1), 1e-12)
    t = np.clip(((P[:, None, :] - A[None]) * AB[None]).sum(2) / L2[None], 0, 1)
    Q = A[None] + t[..., None] * AB[None]
    return np.sqrt(((P[:, None, :] - Q) ** 2).sum(2)).min(1)


def _planar_contour(points, normal, alpha_value, inflation_factor):
    """Patch rim the way SAVI contours loops: points projected on the plane,
    stable alpha shape (convex hull fallback), vertices projected back onto
    the plane, closed, then offset by ``inflation_factor``."""
    from .contour_geometry import stable_alpha_shape, contour_consistency, enclosed_area
    from .utils import project_onto_plane, inflate_loop_curve
    from shapely.geometry import Polygon, MultiPolygon
    from scipy.spatial import ConvexHull, KDTree
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    centre = points.mean(0)
    p2 = project_onto_plane(points, n, centre)
    checks = {'method': 'convex_hull', 'events': []}
    verts = None
    if alpha_value is not None and alpha_value > 0 and len(points) >= 4:
        try:
            shp = stable_alpha_shape(p2, alpha_value)
            poly = shp if isinstance(shp, Polygon) else (max(shp.geoms, key=lambda g: g.area)
                                                          if isinstance(shp, MultiPolygon) else None)
            if poly is not None and poly.exterior is not None:
                bd = np.array(poly.exterior.coords)
                chk = contour_consistency(p2, bd)
                checks.update(method='alpha_triangle_union', alpha=chk)
                if not ({'degenerate_area', 'invalid_polygon'} & set(chk['reasons'])):
                    tree = KDTree(p2)
                    idx = list(dict.fromkeys(int(tree.query(q)[1]) for q in bd[:-1]))
                    if len(idx) >= 3:
                        verts = points[idx]
        except Exception as e:      # same fallback as the loop contour
            checks['events'].append('alpha_exception_convex_fallback:' + repr(e)[:80])
    if verts is None:
        checks['method'] = 'convex_hull'
        try:
            h = ConvexHull(p2)
            verts = points[h.vertices]
        except Exception:
            return None
    pts = verts - np.outer((verts - centre) @ n, n)          # onto the fault plane
    pts = [list(p) for p in pts] + [list(pts[0])]
    pts = np.asarray(inflate_loop_curve(pts, n, inflation_factor))
    checks['after_offset'] = contour_consistency(p2, project_onto_plane(pts, n, centre), offset=inflation_factor)
    length = float(np.linalg.norm(np.diff(pts, axis=0, append=pts[:1]), axis=1).sum())
    md = max((np.linalg.norm(a - b) for a, b in itertools.combinations(verts, 2)), default=0.0)
    return dict(points=pts, hull_area=enclosed_area(pts, n), length=length, max_diameter=float(md), contour_diagnostics=checks)


def _patch_record(k, p, nodes, box, a, alpha_value, inflation_factor, min_units=7):
    n_int = np.asarray(p['plane'], int)
    n = n_int / np.sqrt(3.0)
    v = np.asarray(p['variant'], int)
    U = np.asarray(p['units'], float).reshape(len(p['units']), -1)
    M = U[:, 4:7]
    M = M[0] + _mi(M - M[0], box)
    h = M @ n
    kinds = np.array([nodes[i][7] for i in p['nodes']], int) if nodes else np.zeros(0, int)
    rec = dict(patch_index=k, plane=n_int.tolist(), variant=v.tolist(), burgers_vector=v.tolist(),
               burgers_type=SHOCKLEY, burgers_coeff=1.0 / 6.0, burgers_magnitude=float(a / np.sqrt(6.0)),
               layer_pair=int(p['layer_pair']), height=float(p['height']),
               n_units=int(len(U)), n_pairs=int(len(p['nodes'])),
               habit_plane=dict(indices=tuple(int(x) for x in n_int), family='{111}', type='close-packed',
                                confidence='high', angle_deviation=0.0, rms_fit_error=float(np.std(h))),
               evidence=dict(n_units=int(len(U)), n_subthreshold=int((kinds == 2).sum()),
                             n_threshold_pairs=int((kinds == 1).sum()),
                             mag_min_med_max=[float(U[:, 2].min()), float(np.median(U[:, 2])), float(U[:, 2].max())],
                             ang_med_max=[float(np.median(U[:, 3])), float(U[:, 3].max())],
                             thickness=float(np.ptp(h))),
               _mids=M)
    c = _planar_contour(M, n, alpha_value, inflation_factor) if len(M) >= 3 else None
    if c:
        rec.update(c)
        rec['R_eq'] = float(np.sqrt(c['hull_area'] / np.pi))
    rec['inner_partials'] = _inner_partials(p, rec, M, n, box, a, alpha_value, inflation_factor, min_units)
    return rec


def _inner_partials(p, rec, M, n, box, a, alpha_value, inflation_factor, min_units):
    """Second partial of a patch with a hole: units chained to the patch in its
    layer pair whose jump is a perfect 1/2<110> w (both partials passed). Their
    rim is a Shockley partial with b = w - variant, if that is an in-plane
    1/6<112>, the units lie inside the patch rim and there are >= min_units."""
    from shapely.geometry import Polygon, Point as SPoint
    from .utils import project_onto_plane
    out = []
    v = np.asarray(p['variant'], int)
    n_int = np.asarray(p['plane'], int)
    inpl = {tuple(x) for x in V112 if x @ n_int == 0}
    outer = None
    if 'points' in rec:
        outer = Polygon(project_onto_plane(np.asarray(rec['points'])[:-1], n, M.mean(0)))
    for g in p.get('inner') or []:
        W = np.asarray(g['units'], float).reshape(len(g['units']), -1)
        Q = M[0] + _mi(W[:, 4:7] - M[0], box)
        w = np.asarray(g['variant'], int)
        b6 = 3 * w - v
        q2 = project_onto_plane(Q, n, M.mean(0))
        inside = float(np.mean([outer.covers(SPoint(x)) for x in q2])) if outer is not None and outer.is_valid else None
        r = dict(perfect_jump=w.tolist(), n_units=int(len(W)),
                 mag_med=float(np.median(W[:, 2])), ang_med=float(np.median(W[:, 3])),
                 burgers_vector=b6.tolist(), inside_fraction=inside,
                 is_partial=bool(tuple(b6) in inpl and len(W) >= min_units and (inside or 0) >= 0.5))
        if r['is_partial']:
            r.update(burgers_type=SHOCKLEY, perfect_burgers_type='1/2<110>')
            cc = _planar_contour(Q, n, alpha_value, inflation_factor) if len(Q) >= 3 else None
            if cc:
                r.update(cc, points=np.asarray(cc['points']).tolist())
                r['R_eq'] = float(np.sqrt(cc['hull_area'] / np.pi))
        out.append(r)
    return out


def _perfect_loops(cascade):
    """(cid, index, loop, b6) for loops with a perfect 1/2<110> Burgers vector."""
    out = []
    box = cascade.get('box')
    for cid, lst in (cascade.get('loops') or {}).items():
        if cid == LOOP_KEY:
            continue
        for i, lp in enumerate(lst or []):
            of = lp.get('orient_full')
            if str(lp.get('burgers_type')) != '1/2<110>' or of is None or isinstance(of, dict):
                continue
            o = np.asarray(of, float).ravel()
            if len(o) != 3 or sorted(np.abs(np.rint(o)).astype(int).tolist()) != [0, 1, 1]:
                continue
            pts = np.asarray(lp.get('points') or [], float) if not isinstance(lp.get('points'), np.ndarray) \
                else np.asarray(lp['points'], float)
            if len(pts) < 2:
                continue
            out.append((cid, i, lp, 3 * np.rint(o).astype(int), one_image(pts, box)))
    return out


def _frank_loops(cascade):
    """(cid, index, loop, b6, points) for Frank loops, b = 1/3<111> (b6 = a/6 units)."""
    out = []
    box = cascade.get('box')
    for cid, lst in (cascade.get('loops') or {}).items():
        if cid == LOOP_KEY:
            continue
        for i, lp in enumerate(lst or []):
            of = lp.get('orient_full')
            if str(lp.get('burgers_type')) != '1/3<111>' or of is None or isinstance(of, dict):
                continue
            o = np.rint(np.asarray(of, float).ravel()).astype(int)
            if len(o) != 3 or sorted(np.abs(o).tolist()) != [1, 1, 1]:
                continue
            pts = np.asarray(lp.get('points') if lp.get('points') is not None else [], float)
            if len(pts) >= 2:
                out.append((cid, i, lp, 2 * o, one_image(pts, box)))
    return out


def outside_frank_layers(M, ref, b6, a, box):
    """Mask of the bond midpoints M (m,3) that lie outside the fault layer of a Frank
    loop with centre ``ref`` and Burgers vector ``b6`` (along its plane normal)."""
    M = np.asarray(M, float).reshape(-1, 3)
    n0 = np.asarray(b6, float) / np.linalg.norm(b6)
    z = _mi(M - ref, box) @ n0 / (a / np.sqrt(3.0))
    return np.abs(z) >= FRANK_ZONE


def reassign_frank_layer(cascade):
    """Split the patches attached to Frank loops into rim and fault layer (in place).

    A patch is rim ('frank_rim') when at least half of its units lie outside the
    loop's own fault layer, else it is that layer seen on an inclined plane
    ('frank_layer'). Writes ``outside_fault_layers`` (the fraction) on the patch
    records, keeps ``loop['frank_rim']`` and ``loop['frank_layer']`` in step, and
    returns the number of 'frank_layer' patches. Safe to call again."""
    raw = cascade.get('fault_patches') or []
    if str(cascade.get('structure', '')).lower() != 'fcc' or not raw:
        return 0
    a = float(cascade['lat_param'])
    box = np.asarray(cascade.get('box', [0, 0, 0]), float)
    faults = {f.get('patch_index'): f for f in cascade.get('shockley_faults') or []}
    n_layer = 0
    for cid, i, lp, b6, pts in _frank_loops(cascade):
        views = list(lp.get('frank_rim') or []) + list(lp.get('frank_layer') or [])
        if not views:
            continue
        rim, layer = [], []
        for r in views:
            k = r.get('patch_index')
            U = np.asarray(raw[k].get('units') or [], float) if k is not None and k < len(raw) else np.zeros((0, 7))
            frac = float(outside_frank_layers(U[:, 4:7], pts.mean(0), b6, a, box).mean()) if len(U) else 1.0
            role = 'frank_rim' if frac >= 0.5 else 'frank_layer'
            for d in (r, faults.get(k)):
                if d is not None:
                    d['role'] = role
                    d['outside_fault_layers'] = frac
            (rim if role == 'frank_rim' else layer).append(r)
        for key, lst in (('frank_rim', rim), ('frank_layer', layer)):
            if lst:
                lp[key] = lst
            else:
                lp.pop(key, None)
        n_layer += len(layer)
    return n_layer


def _frank_check(rec, loop, box, touch):
    """Patch at the rim of a Frank loop on an inclined {111}: variant v with
    +-b - v a 1/6<110> (stair-rod), i.e. the Shockley half of b = 1/3<111>
    -> 1/6<110> + 1/6<112> on that plane."""
    cid, i, lp, b6, pts = loop
    ref = pts.mean(0)
    Mu = ref + _mi(rec['_mids'] - ref, box)
    dist = _seg_dist(Mu, pts, np.roll(pts, -1, axis=0))
    n = np.asarray(rec['plane'], int)
    v = np.asarray(rec['variant'], int)
    inclined = abs(int(n @ (b6 // 2))) != 3
    sr = [s * b6 - v for s in (1, -1) if _family(s * b6 - v) == '<011>']
    return dict(cid=str(cid), loop_index=i, b=(b6 // 2).tolist(), touch_distance=float(dist.min()),
                touches=bool(dist.min() <= touch), inclined=bool(inclined),
                stair_rod=(sr[0].tolist() if sr else None))


def _parent_check(rec, loop, box, touch):
    cid, i, lp, b6, pts = loop
    M = rec['_mids']
    ref = pts.mean(0)
    Mu = ref + _mi(M - ref, box)
    A, B = pts, np.roll(pts, -1, axis=0)
    dist = _seg_dist(Mu, A, B)
    n = np.asarray(rec['plane'], int)
    v = tuple(rec['variant'])
    contains = int(b6 @ n) == 0
    sign = 1 if v in shockley_partials(b6, n) else (-1 if v in shockley_partials(-b6, n) else 0)
    return dict(cid=str(cid), loop_index=i, b=(b6 // 3).tolist(), touch_distance=float(dist.min()),
                touches=bool(dist.min() <= touch), plane_contains_b=bool(contains),
                variant_is_partial_of_b=bool(sign != 0), sign=sign, _dist=dist)


def attach_shockley_faults(cascade, alpha_value=0.03, inflation_factor=-0.8, touch_nn=TOUCH_NN):
    """Turn AnuVikar's accepted fault patches into results (in place).

    Adds ``cascade['shockley_faults']`` (one record per patch, role 'ribbon',
    'frank_rim', 'frank_layer' or 'free_loop'), ``loop['ribbons']`` on parent perfect loops and free Shockley
    loops under ``cascade['loops']['shockley']``. Returns a small summary.
    """
    if str(cascade.get('structure', '')).lower() != 'fcc' or 'fault_patches' not in cascade:
        return dict(n_patches=0, n_ribbons=0, n_free=0)
    a = float(cascade['lat_param'])
    box = np.asarray(cascade.get('box', [0, 0, 0]), float)
    nodes = cascade.get('fault_pairs') or []
    touch = touch_nn * a / np.sqrt(2.0)
    min_units = int((cascade.get('fault_stream') or {}).get('min_units', 6))
    recs = [_patch_record(k, p, nodes, box, a, alpha_value, inflation_factor, min_units)
            for k, p in enumerate(cascade.get('fault_patches') or [])]
    loops = _perfect_loops(cascade)
    franks = _frank_loops(cascade)
    from .rim_fault import closed_from_patches
    faces = closed_from_patches(cascade)[1]
    free = []
    for rec in recs:
        checks = [_parent_check(rec, lp, box, touch) for lp in loops]
        near = [c for c in checks if c['touches']]
        ok = [c for c in near if c['plane_contains_b'] and c['variant_is_partial_of_b'] and rec['patch_index'] not in faces]
        rec['near_loops'] = [{k: v for k, v in c.items() if not k.startswith('_')} for c in near]
        fr = [] if ok else [f for f in (_frank_check(rec, fl, box, touch) for fl in franks)
                            if f['touches'] and f['inclined'] and f['stair_rod']]
        if ok:
            best = min(ok, key=lambda c: c['touch_distance'])
            lp = next(l for l in loops if str(l[0]) == best['cid'] and l[1] == best['loop_index'])
            b6 = best['sign'] * lp[3]
            v = np.asarray(rec['variant'], int)
            rec.update(role='ribbon', parent=dict(cid=best['cid'], loop_index=best['loop_index']),
                       parent_check={k: v_ for k, v_ in best.items() if not k.startswith('_')},
                       touch_distance=best['touch_distance'],
                       parent_burgers=(b6 // 3).tolist(), leading_partial=v.tolist(),
                       trailing_partial=(b6 - v).tolist(),
                       ribbon_width=float(best['_dist'].max()))
            lp[2].setdefault('ribbons', []).append(rec)
        elif fr:
            best = min(fr, key=lambda f: f['touch_distance'])
            fl = next(l for l in franks if str(l[0]) == best['cid'] and l[1] == best['loop_index'])
            rec.update(role='frank_rim', parent=dict(cid=best['cid'], loop_index=best['loop_index']),
                       parent_check=best, touch_distance=best['touch_distance'],
                       stair_rod_a6=best['stair_rod'])
            fl[2].setdefault('frank_rim', []).append(rec)
        else:
            rec.update(role='free_loop', parent=None,
                       parent_check=rec['near_loops'][0] if rec['near_loops'] else None,
                       touch_distance=min((c['touch_distance'] for c in checks), default=None))
            free.append(rec)
    # stair-rod geometry between ribbons of one loop on intersecting planes
    for _, _, lp, b6, pts in loops:
        rbs = lp.get('ribbons') or []
        for r1, r2 in itertools.combinations(rbs, 2):
            if r1['plane'] == r2['plane']:
                continue
            ref = pts.mean(0)
            m1, m2 = ref + _mi(r1['_mids'] - ref, box), ref + _mi(r2['_mids'] - ref, box)
            gap = float(np.sqrt(((m1[:, None] - m2[None]) ** 2).sum(2)).min())
            l1 = np.asarray(r1['leading_partial']) * (1 if r1['parent_burgers'] == (b6 // 3).tolist() else -1)
            l2 = np.asarray(r2['leading_partial']) * (1 if r2['parent_burgers'] == (b6 // 3).tolist() else -1)
            sr = (l1 - l2).tolist()
            line = np.cross(r1['plane'], r2['plane'])
            info = dict(planes=[r1['plane'], r2['plane']], line_direction=line.tolist(), gap=gap,
                        adjacent=bool(gap <= touch), burgers_a6=sr,
                        type=('1/6<110>' if _family(sr) == '<011>' else '1/3<100>' if _family(sr) == '<002>'
                              else 'none' if not any(sr) else _family(sr)))
            for r, other in ((r1, r2), (r2, r1)):
                r.setdefault('stair_rod', []).append(dict(info, with_patch=other['patch_index']))
    # loop records for free Shockley loops
    out_loops = []
    for j, rec in enumerate(free):
        if 'points' not in rec:
            continue
        rec['loop_index'] = j
        out_loops.append(rec)
    views = []
    for r in out_loops:
        views.append(_loop_view(r))
        for ip in r.get('inner_partials') or []:
            if ip.get('is_partial') and 'points' in ip:
                views.append(_inner_view(r, ip, len(views)))
    if views:
        cascade.setdefault('loops', {})[LOOP_KEY] = views
    # compatible dissociation fields on parent loops
    for _, _, lp, b6, _ in loops:
        rbs = lp.get('ribbons') or []
        da = lp.setdefault('dissociation_analysis', {})
        da.setdefault('decision_trace', {})
        da['fault_patch'] = dict(n_ribbons=len(rbs), patches=[r['patch_index'] for r in rbs])
        if rbs:
            da['decision_trace']['heuristic'] = dict(is_dissociated=da.get('is_dissociated'),
                                                     trigger=da['decision_trace'].get('trigger'))
            da['is_dissociated'] = True
            da['mode'] = 'fault_patch'
            da['partial_directions'] = [x for r in rbs for x in (r['leading_partial'], r['trailing_partial'])]
            da['ribbon_width'] = max(r['ribbon_width'] for r in rbs)
            da['decision_trace']['trigger'] = 'fault_patch_ribbon'
        if rbs:
            lp['ribbons'] = [_ribbon_view(r) for r in rbs]
    for _, _, lp, _, _ in franks:
        if lp.get('frank_rim'):
            lp['frank_rim'] = [_strip(r) for r in lp['frank_rim']]
    for r in recs:
        r.pop('_mids', None)
    cascade['shockley_faults'] = [_strip(r) for r in recs]
    n_layer = reassign_frank_layer(cascade)
    summ = dict(n_patches=len(recs), n_ribbons=sum(r['role'] == 'ribbon' for r in recs),
                n_frank_rim=sum(r['role'] == 'frank_rim' for r in cascade['shockley_faults']), n_free=len(out_loops))
    if n_layer:
        summ['n_frank_layer'] = n_layer
    ds = cascade.setdefault('dissociation_summary', {})
    ds['fault_patch'] = summ
    if 'n_dissociated' in ds:
        ds['n_dissociated_heuristic'] = ds['n_dissociated']
        ds['n_dissociated'] = sum(bool((lp.get('dissociation_analysis') or {}).get('is_dissociated'))
                                  for cid, lst in cascade['loops'].items() if cid != LOOP_KEY for lp in lst)
    return summ


def _strip(r):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items() if not k.startswith('_')}


def _ribbon_view(r):
    return _strip(r)


def _loop_view(r):
    """A loop record of its own kind, with the usual loop keys."""
    rr = _strip(r)
    pts = np.asarray(r['points'], float)
    R = np.sqrt(r['hull_area'] / np.pi)
    return dict(loop_index=r['loop_index'], coord_indices=[], points=pts, orient=None,
                orient_full=np.asarray(r['variant'], int), length=r['length'], is_significant=True,
                loop_type='shockley_fault', faulted=True, line_source='fault_patch',
                component_size=r['n_units'], comp_label=r['patch_index'], n_sia=0,
                hull_area=r['hull_area'], circular_length=float(2 * np.pi * R), circular_diameter=float(2 * R),
                max_diameter=r['max_diameter'], contour_diagnostics=r['contour_diagnostics'],
                burgers_type=SHOCKLEY, burgers_coeff=1.0 / 6.0, burgers_magnitude=r['burgers_magnitude'],
                burgers_vector=list(r['variant']), burgers_confidence=1.0, burgers_method='fault_patch',
                habit_plane=r['habit_plane'], projection=dict(source='fault_plane', reason='fault_patch',
                                                              normal=(np.asarray(r['plane']) / np.sqrt(3)).tolist(),
                                                              center=pts[:-1].mean(0).tolist()),
                fault=dict(patch_index=r['patch_index'], layer_pair=r['layer_pair'], height=r['height'],
                           evidence=r['evidence'], R_eq=r.get('R_eq'), near_loops=rr.get('near_loops')))


def _inner_view(r, ip, index):
    """Loop record of the inner Shockley partial of an annular patch."""
    pts = np.asarray(ip['points'], float)
    R = np.sqrt(ip['hull_area'] / np.pi)
    return dict(loop_index=index, coord_indices=[], points=pts, orient=None,
                orient_full=np.asarray(ip['burgers_vector'], int), length=ip['length'], is_significant=True,
                loop_type='shockley_partial_inner', faulted=True, line_source='fault_patch_inner',
                component_size=ip['n_units'], comp_label=r['patch_index'], n_sia=0,
                hull_area=ip['hull_area'], circular_length=float(2 * np.pi * R), circular_diameter=float(2 * R),
                max_diameter=ip['max_diameter'], contour_diagnostics=ip['contour_diagnostics'],
                burgers_type=SHOCKLEY, burgers_coeff=1.0 / 6.0, burgers_magnitude=r['burgers_magnitude'],
                burgers_vector=list(ip['burgers_vector']), burgers_confidence=1.0, burgers_method='fault_patch_inner',
                habit_plane=r['habit_plane'],
                fault=dict(patch_index=r['patch_index'], outer_partial=list(r['variant']),
                           perfect_jump=ip['perfect_jump'], inside_fraction=ip['inside_fraction'],
                           R_eq=ip.get('R_eq'), layer_pair=r['layer_pair']))
