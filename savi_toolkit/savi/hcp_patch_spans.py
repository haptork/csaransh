"""Use finite, field-measured stacking patches to check signed basal spans."""
import numpy as np
from scipy.spatial import cKDTree


class Patch:
    def __init__(self, record):
        self.center = np.asarray(record['center_A'])
        self.normal = np.asarray(record['normal'])
        self.sites = cKDTree(np.asarray(record['surface_offsets_A']))
        self.record = record
        self.shear = None

    def crossing(self, center, u, v, radius, box, a):
        delta = center - self.center
        delta -= box * np.rint(delta / box)
        x, y = radius * (self.normal @ np.asarray([u, v]).T)
        height = float(delta @ self.normal)
        amplitude = np.hypot(x, y)
        if abs(height) >= amplitude - 1.e-10:
            return 0
        middle = np.arctan2(y, x)
        half = np.arccos(-height / amplitude)
        angles = np.array([middle-half, middle+half])
        hits = delta + radius * (np.cos(angles)[:,None]*u + np.sin(angles)[:,None]*v)
        inside = self.sites.query(hits)[0] <= .65*a
        return int(inside[0]) - int(inside[1])


def _crossings(patches, center, u, v, radius, box, a):
    return [p.crossing(center, u, v, radius, box, a) for p in patches]


def _patch_shears(records, box, a):
    patches = [Patch(p) for p in records if p.get('surface_offsets_A')]
    for i, patch in enumerate(patches):
        support = {}
        for probe in patch.record['edge_probes']:
            center = patch.center + probe['offset_A']
            for r, vector in zip((1.25,1.75,2.25), probe['vectors_sixths']):
                if vector is None or vector[2] or vector[0]**2 + 3*vector[1]**2 != 12:
                    continue
                hits = _crossings(patches, center, np.array(probe['outward']), patch.normal, r*a, box, a)
                if abs(hits[i]) != 1 or sum(map(abs,hits)) != 1:
                    continue
                shear = tuple(v*hits[i] for v in vector)
                support.setdefault(shear, set()).add(tuple(probe['offset_A']))
        supported = [s for s, locations in support.items() if len(locations)>=2]
        if len(supported)==1:
            patch.shear = np.asarray(supported[0])
        patch.record['edge_shear_sixths'] = patch.shear.tolist() if patch.shear is not None else None
    return patches


def _confirmed_runs(points, supported):
    index = np.flatnonzero(supported)
    result = []
    for run in np.split(index, np.flatnonzero(np.diff(index)!=1)+1):
        if len(run)>=2:
            p = np.asarray(points)[run]
            result.append(dict(first_index=int(run[0]), last_index=int(run[-1]), points=p.tolist(),
                               length_A=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())))
    return result


def _supported_rims(analysis, a, c):
    """supported enclosures: cluster -> (rim polyline, enclosed vector in Å)"""
    unit = np.array([a, np.sqrt(3) * a, c if c else 1.598 * a])
    out = {}
    for r in (analysis.get('basal_parent_winding') or {}).get('rims', []):
        if r.get('status') != 'supported_enclosed_translation':
            continue
        h = r.get('habit') or {}
        t = np.linspace(0, 2 * np.pi, 361)[:-1]
        if r.get('geometry') == 'fitted_habit' and h.get('normal'):
            n = np.asarray(h['normal'], float); u = np.asarray(h['major_axis'], float); w = np.cross(n, u)
            ring = np.asarray(h.get('center_A', r['center_A']), float) + h['semi_axes_A'][0] * np.cos(t)[:, None] * u \
                + h['semi_axes_A'][1] * np.sin(t)[:, None] * w
            vec = h.get('inferred_parent', {}).get('burgers_vector_A')
        else:
            ring = np.asarray(r['center_A'], float) + r['radius_A'] * np.column_stack([np.cos(t), np.sin(t), 0 * t])
            vec = None
        if vec is None:
            vec = np.asarray(r['vector_sixths'], float) / 6 * unit
        out[str(r['cluster_id'])] = (ring, np.asarray(vec, float))
    return out


def _own_mask(b):
    good = np.zeros(len(b['points']), bool)
    for st in b.get('field_verification', {}).get('stretches', []):
        good[st['first_index']:st['last_index'] + 1] = True
    return good


def _canonical_b(b, box):
    """the branch vector for the line sense +scan axis (a branch stored in reverse order carries -b)"""
    P = np.asarray(b['points'], float); ax = b['scan_axis']
    d = np.diff(P[:, ax]); d -= box[ax] * np.rint(d / box[ax])
    return (1. if d.sum() >= 0 else -1.) * np.asarray(b['burgers_vector'], float)


def _chords(P, box, k=2):
    """unit tangents from chords over +-k points (minimum image)"""
    n = len(P); T = np.zeros_like(P)
    for i in range(n):
        d = P[min(n - 1, i + k)] - P[max(0, i - k)]; d -= box * np.rint(d / box)
        T[i] = d / max(np.linalg.norm(d), 1e-12)
    return T


def _runs_pbc(points, mask, box):
    P = np.asarray(points, float); out = []
    index = np.flatnonzero(mask)
    for run in np.split(index, np.flatnonzero(np.diff(index) != 1) + 1):
        if len(run) >= 2:
            d = np.diff(P[run], axis=0); d -= box * np.rint(d / box)
            out.append(dict(first_index=int(run[0]), last_index=int(run[-1]), points=P[run].tolist(),
                            length_A=float(np.linalg.norm(d, axis=1).sum())))
    return out


def _ring_arc(ring):
    """arc length along a closed ring between two of its points: cumulative segment lengths, the shorter way"""
    seg = np.linalg.norm(np.diff(ring, axis=0, append=ring[:1]), axis=1); cum = np.concatenate([[0.], np.cumsum(seg)])
    def arc(k1, k2):
        d = abs(cum[k1] - cum[k2]); return float(min(d, cum[-1] - d))
    return arc


def _axial_step(Q, ax, box, a):
    """median sample spacing along the scan axis, from minimum-image differences"""
    if len(Q) < 2:
        return a
    d = np.diff(Q[:, ax]); d -= box[ax] * np.rint(d / box[ax])
    return float(np.median(np.abs(d)))


def _pair_points(b, o, ring, box, a, c):
    """Per point of b: does o run alongside it as the other edge of the same basal fault ribbon on this rim?
    The partner point is the one at the same position along the scan axis. Both points must pass their own
    winding; the separation (axial part removed) is 0.5-3.5a and lies in the basal sheet (|dz| <= c/4); its
    midpoint is within 1.5a of the enclosure ellipse, and the two nearest rim points are within 2a of arc of
    each other (the same local arc, not opposite sides); the two lines run parallel (|cos| >= 0.8) and along
    the rim (|cos| >= 0.7)."""
    P, Q = np.asarray(b['points'], float), np.asarray(o['points'], float); ax = b['scan_axis']
    TP, TQ = _chords(P, box), _chords(Q, box)
    rt = np.roll(ring, -1, 0) - np.roll(ring, 1, 0); rt /= np.linalg.norm(rt, axis=1)[:, None]
    arc_between = _ring_arc(ring)
    own_q = _own_mask(o)
    step = _axial_step(Q, ax, box, a)
    ok = np.zeros(len(P), bool); j_of = np.full(len(P), -1); sep = np.full(len(P), np.nan)
    def nearest(x):
        d = ring - x; d -= box * np.rint(d / box); dn = np.linalg.norm(d, axis=1); k = int(np.argmin(dn)); return k, dn[k]
    for i, p in enumerate(P):
        da = Q[:, ax] - p[ax]; da -= box[ax] * np.rint(da / box[ax]); j = int(np.argmin(np.abs(da)))
        if abs(da[j]) > .6 * step + .1:
            continue
        s = Q[j] - p; s -= box * np.rint(s / box); s[ax] = 0.
        dist = float(np.linalg.norm(s)); km, dm = nearest(p + s / 2); k1, _ = nearest(p); k2, _ = nearest(p + s)
        arc = arc_between(k1, k2)
        j_of[i] = j; sep[i] = dist
        ok[i] = bool(own_q[j] and .5 * a <= dist <= 3.5 * a and abs(s[2]) <= c / 4 and dm <= 1.5 * a and arc <= 2 * a
                     and abs(TP[i] @ TQ[j]) >= .8 and abs(TP[i] @ rt[km]) >= .7)
    return ok, j_of, sep


def _pair_on_enclosure(analysis, box, a, c):
    """Two basal partials of one cluster that together carry the cluster's supported enclosure, as the two
    edges of one basal fault ribbon on the enclosure's rim (an <a> loop's rim dissociated on the basal plane).
    The enclosure measures the pair's net vector on an independent path; it never selects partners: at each
    point the partner must be unique and reciprocal, otherwise the point is a tie and counts for nothing.
    Vectors are compared for a common line sense (+scan axis). Only points that pass the branch's own winding
    count, in runs of at least 2a with one partner."""
    c = c or 1.598 * a
    rims = _supported_rims(analysis, a, c)
    cand = [b for b in analysis.get('branches', []) if b.get('family') == 'basal_partial'
            and b.get('field_verification', {}).get('status') == 'supported' and str(b.get('cluster_id')) in rims]
    canon = {b['line_id']: _canonical_b(b, box) for b in cand}
    valid = {}
    for b in cand:
        ring, vec = rims[str(b['cluster_id'])]
        for o in cand:
            if o is b or str(o['cluster_id']) != str(b['cluster_id']) or o['scan_axis'] != b['scan_axis']:
                continue
            s = canon[b['line_id']] + canon[o['line_id']]
            if min(np.linalg.norm(s - vec), np.linalg.norm(s + vec)) > .25:
                continue
            valid[b['line_id'], o['line_id']] = _pair_points(b, o, ring, box, a, c)
    def partner(lid, i):
        hits = [o for (l, o), v in valid.items() if l == lid and v[0][i]]
        return hits[0] if len(hits) == 1 else ('tie' if hits else None)
    for b in cand:
        if (b.get('corroboration') or {}).get('status') == 'supported':
            continue
        lid = b['line_id']; own = _own_mask(b); n = len(b['points'])
        mate = np.full(n, -1); ties = 0
        for i in range(n):
            p = partner(lid, i)
            if p == 'tie':
                ties += 1
                continue
            if p is None or not own[i] or partner(p, int(valid[lid, p][1][i])) != lid:
                continue
            mate[i] = p
        runs = []
        for p in sorted(set(mate[mate >= 0].tolist())):
            for r in _runs_pbc(b['points'], mate == p, box):
                if r['length_A'] >= 2 * a:
                    sp = valid[lid, p][2][r['first_index']:r['last_index'] + 1]
                    r.update(partner_line_id=int(p), separation_A=round(float(np.median(sp)), 2)); runs.append(r)
        if runs:
            b['corroboration'] = dict(status='supported', method='dissociated_pair_on_enclosure',
                                      stretches=sorted(runs, key=lambda r: r['first_index']))
        elif ties:
            b.setdefault('corroboration', dict(status='unresolved', stretches=[])).update(reason='ambiguous_partner', tied_points=ties)


def corroborate(analysis, field, box, a, c=None):
    """Keep direct winding and corroboration by a separate placement distinguishable."""
    clusters = {str(r['cluster_id']): r for r in analysis.get('composite_patches',{}).get('clusters',[])}
    mixed = {o['cluster_id'] for o in field.get('objects',[]) if o['signature']=='mixed_rim_c_loop'}
    rims = {str(r['cluster_id']):r for r in analysis.get('basal_parent_winding',{}).get('rims',[])}
    by_cluster = {}
    for b in analysis.get('branches',[]):
        direct = b.get('field_verification',{})
        cid = str(b.get('cluster_id'))
        out = dict(status='unresolved', stretches=[])
        b['corroboration'] = out
        if b['family'] == 'prismatic_partial':
            # A first-prism track has no direct-winding check of its own; the separately measured
            # enclosure of its cluster can corroborate it: a supported first-prism partial loop on
            # the fitted habit, with the track's vector (up to line sense), and the track within
            # the scan resolution (2.95a, as for mixed rims) of that loop's rim.
            rim = rims.get(cid) or {}
            h = rim.get('habit') or {}
            ev = (h.get('inferred_parent') or {}).get('burgers_vector_A')
            if rim.get('status') == 'supported_enclosed_translation' and rim.get('family') == 'prism' and ev:
                bv, ev = np.asarray(b['burgers_vector'], float), np.asarray(ev, float)
                if abs(bv @ ev) > .95 * np.linalg.norm(bv) * np.linalg.norm(ev):
                    n = np.asarray(h['normal'], float); u = np.asarray(h['major_axis'], float); w = np.cross(n, u)
                    t = np.linspace(0, 2 * np.pi, 361)[:-1]
                    ring = np.asarray(h['center_A'], float) + h['semi_axes_A'][0] * np.cos(t)[:, None] * u \
                        + h['semi_axes_A'][1] * np.sin(t)[:, None] * w
                    d = np.asarray(b['points'], float)[:, None, :] - ring[None]
                    d -= box * np.rint(d / box)
                    near = np.linalg.norm(d, axis=-1).min(axis=1) <= 2.95 * a
                    # only stretches along the rim, at least 2a long: a track that touches the rim
                    # where it crosses it confirms nothing
                    runs = [r for r in _confirmed_runs(b['points'], near) if r['length_A'] >= 2 * a]
                    out.update(method='first_prism_enclosure', stretches=runs)
            if out['stretches']:
                out['status'] = 'supported'
            continue
        if direct.get('status')!='supported':
            continue
        if b['family']=='c/2+p' and cid in mixed and cid in rims:
            # The independently placed disc sectors support mixed axial content
            # on the same rim. The signed local variant comes from the span.
            rim=rims[cid]
            pts=np.asarray(b['points']) - rim['center_A']
            pts-=box*np.rint(pts/box)
            radial=np.linalg.norm(pts[:,:2],axis=1)
            near=np.hypot(radial-rim['radius_A'],pts[:,2]) <= 2.95*a
            good=np.zeros(len(pts),bool)
            for stretch in direct['stretches']:
                good[stretch['first_index']:stretch['last_index']+1]=True
            out.update(method='local_winding_and_mixed_rim', stretches=_confirmed_runs(b['points'], good & near))
        elif b['family']=='basal_partial' and cid in clusters:
            if cid not in by_cluster:
                by_cluster[cid] = _patch_shears(clusters[cid]['patches'],box,a)
            patches=by_cluster[cid]
            if not patches:
                continue
            u,v=np.eye(3)[[(b['scan_axis']+1)%3,(b['scan_axis']+2)%3]]
            # readings and patch crossings are taken about +scan axis: compare with b for that line sense
            expected=np.rint(6*_canonical_b(b, box) / [a,np.sqrt(3)*a,1]).astype(int)
            good=[]
            for pt,row in zip(b['points'],direct['vectors_sixths']):
                matching=0
                for radius, observed in zip(direct['radii_a'],row):
                    if observed!=expected.tolist():
                        continue
                    hits=_crossings(patches,np.array(pt),u,v,radius*a,box,a)
                    linked=[(h,p) for h,p in zip(hits,patches) if h]
                    if not linked or any(p.shear is None for h,p in linked):
                        continue
                    predicted=sum(h*p.shear for h,p in linked)
                    matching+=int(np.array_equal(predicted,expected))
                good.append(matching>=2 and all(vv is None or vv==expected.tolist() for vv in row))
            out.update(method='signed_patch_shear_and_local_winding',stretches=_confirmed_runs(b['points'],good))
        if out['stretches']:
            out['status']='supported'
    _pair_on_enclosure(analysis, box, a, c)
