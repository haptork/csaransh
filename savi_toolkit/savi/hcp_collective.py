"""Collective displacement behind an HCP interstitial contour, from the saved SIA line axes.

The defects of a loop are displaced along one common direction. Where the saved line axes of a contour have no
common direction, the contour outlines a disordered cluster, not a loop.

Members: the cluster's SIA lines whose projection on the contour's plane falls on its footprint (3 A margin),
within 15 A of the plane. Two lines agree when their axes are within 20 deg and their centres within 1.6 a.
  share   : share of the members in connected sets of at least MIN_SET agreeing lines (the collective share)
  largest : share of the members in the largest such set
  order   : largest eigenvalue of mean(t t^T); 1 = all parallel, 1/3 = isotropic
'not collective' when share < MIN_SHARE. Contours with fewer than MIN_LINES member lines are not judged.
A vacancy registry region is 'not collective' by its own definition: its pair offsets are split over the three
in-plane directions of each layer.
Calibration (Zr MA3 perfect-only set, 235 contours with an archived independent line extraction): at MIN_SHARE 0.3
that extraction draws a line in 72 % of the collective contours and in 9 % of the others (short arcs of 9 to 22 A).
"""
import math
from typing import Dict, Optional

import numpy as np

from .contour_geometry import one_image

MIN_LINES, MIN_SET, MIN_SHARE = 20, 10, 0.30
PARALLEL_DEG, LINK_A, RIM_MARGIN, PLANE_REACH = 20.0, 1.6, 3.0, 15.0


def measure(X, T, a) -> Dict:
    """Collective share of line axes T (unit, undirected) at centres X."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    n = len(X)
    val = np.linalg.eigvalsh((T[:, :, None] * T[:, None, :]).mean(axis=0))
    pairs = cKDTree(X).query_pairs(LINK_A * a, output_type='ndarray')
    if len(pairs):
        ok = np.abs(np.sum(T[pairs[:, 0]] * T[pairs[:, 1]], axis=1)) >= math.cos(math.radians(PARALLEL_DEG))
        p = pairs[ok]
        _n, lab = connected_components(coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(n, n)), directed=False)
    else:
        lab = np.arange(n)
    sizes = np.bincount(lab)
    return dict(lines=int(n), share=round(float(sizes[sizes >= MIN_SET].sum() / n), 3),
                largest=round(float(sizes.max() / n), 3), sets=int((sizes >= MIN_SET).sum()),
                order=round(float(val[-1]), 3))


def collective_displacement(cascade: Dict, cluster_id, loop: Dict) -> Optional[Dict]:
    """The record for one HCP contour, or None where the rule does not apply (other structures, vacancy loops)."""
    if cascade.get('structure') != 'hcp':
        return None
    if loop.get('line_source') == 'vacancy_registry':
        return dict(verdict='not collective', basis='registry pairs',
                    statement='Vacancy registry region: the pair offsets are split over the three in-plane '
                              'directions of each layer, so there is no common displacement direction.')
    if loop.get('loop_type', 'interstitial') != 'interstitial':
        return None
    if loop.get('dissociated'):
        # the parent loop of a dissociated population: its pieces read different half-steps by construction, and
        # the population was tested against the atoms of the one cut (interface._dissociated_parent)
        return None
    P = one_image(loop.get('points', []), cascade.get('box'))
    a = float(cascade.get('lat_param') or 0)
    if P.ndim != 2 or len(P) < 3 or a <= 0:
        return None
    group = cascade.get('lines') or {}
    group = group.get(cluster_id) or group.get(str(cluster_id)) or {}
    # every saved SIA line with an axis; 'isVac' on a line is its triad alignment grade (0, 1, 2), not a vacancy flag
    lines = [x for x in group.get('lines', []) if getattr(x.get('eq'), 't', None) is not None]
    out = dict(basis='SIA line axes', min_share=MIN_SHARE, min_lines=MIN_LINES)
    if len(lines) < MIN_LINES:
        return dict(out, verdict='not judged', lines=len(lines))
    from shapely.geometry import Polygon, Point
    box = np.asarray(cascade.get('box', np.zeros(3)), float)[:3]
    nearest = lambda d: d - np.where(box > 0, box, 0) * np.rint(d / np.where(box > 0, box, np.inf))
    X = np.array([np.asarray(x['eq'].r, float) + nearest(np.asarray(x['eq'].r2, float) - np.asarray(x['eq'].r, float)) / 2
                  for x in lines])
    T = np.array([x['eq'].t for x in lines], float)
    T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
    c0 = P.mean(axis=0)
    X = c0 + nearest(X - c0)                  # the lines in the periodic image of the contour
    _u, _s, vt = np.linalg.svd(P - c0)
    e1, e2, nrm = vt[0], vt[1], vt[2]
    poly = Polygon(np.c_[(P - c0) @ e1, (P - c0) @ e2]).buffer(0).buffer(RIM_MARGIN)
    on = np.array([poly.contains(Point((x - c0) @ e1, (x - c0) @ e2)) for x in X]) & (np.abs((X - c0) @ nrm) <= PLANE_REACH)
    if on.sum() < MIN_LINES:
        return dict(out, verdict='not judged', lines=int(on.sum()))
    out.update(measure(X[on], T[on], a))
    out['verdict'] = 'collective' if out['share'] >= MIN_SHARE else 'not collective'
    return out


def apply_collective(cascade: Dict) -> int:
    """Analysis step (HCP, frame level, after all loops and composites): judge every contour and store the
    record on it. A contour that is not collective stays in the record as the outline of a disordered cluster,
    but it is no longer a significant loop: ``is_significant`` is cleared (the previous value is kept in the
    record) so loop statistics do not count it, and no stretch of its outline is counted as line either: closed
    Burgers circuits on the atoms around such stretches close in a third of the places, and where they close they
    read the stretch's family 13 % of the time and 0 (no line) 41 % of the time, over 480 stretches of the Zr
    controls (work/hcp_table_fixes_20261209, section H.7). Idempotent. Returns the number of contours set aside."""
    if cascade.get('structure') != 'hcp':
        return 0
    n = 0
    for cid, group in (cascade.get('loops') or {}).items():
        for loop in group:
            if loop.get('hcp_composite_role') == 'member' or loop.get('composite_child'):
                continue
            previous = loop.get('collective') or {}
            record = collective_displacement(cascade, cid, loop)
            if record is None:
                continue
            if record['verdict'] == 'not collective':
                record['was_significant'] = previous.get('was_significant', bool(loop.get('is_significant', True)))
                loop['is_significant'] = False
                n += 1
            elif 'was_significant' in previous:                  # a re-run that now passes restores the flag
                loop['is_significant'] = previous['was_significant']
            loop['collective'] = record
    return n


SMALL_UNREAD = 5      # interstitials
TWO_LAYER = ('<0001>', '1/3<11-23>')      # vectors whose loop inserts or removes two basal layers


def apply_small_unread(cascade: Dict) -> int:
    """A contour read as a composite that carries no composite record (no stretch of its rim was measured) and
    holds SMALL_UNREAD interstitials or fewer has nothing that names it: too few atoms for a rim, no family from
    its members. It stays in the record as an outline and is not counted as a loop (``small_unread``;
    ``is_significant`` cleared). Used only for this case: a small contour with a reading is left as it is
    (Zr <c> ellipse 2 nm at 300 K, one state: 5 interstitials on an outline of 44 A). Idempotent."""
    if cascade.get('structure') != 'hcp':
        return 0
    n = 0
    for group in (cascade.get('loops') or {}).values():
        for loop in group:
            if loop.get('hcp_composite_role') == 'member' or loop.get('composite_child'):
                continue
            atoms = loop.get('n_sia', loop.get('component_size'))
            if atoms is None or int(atoms) > SMALL_UNREAD or loop.get('dissociated'):
                continue
            read_as = loop.get('burgers_type')
            if read_as == 'undetermined' and loop.get('burgers_annotation'):
                from .hcp_family_evidence import contour_class           # the reading it is reported under
                read_as = {'c': '<0001>', 'c+a': '1/3<11-23>'}.get(contour_class(loop['burgers_annotation'])['label'], read_as)
            if loop.get('burgers_type') == '||#' and not (loop.get('composite') or {}).get('segments'):
                loop['small_unread'] = dict(interstitials=int(atoms), limit=SMALL_UNREAD, reason='nothing measured')
            elif read_as in TWO_LAYER and not (loop.get('composite') or {}).get('segments'):
                # A c or c+a loop puts in (or takes out) two basal layers, and the smallest closed outline in a
                # layer holds three atoms: five atoms or fewer cannot be such a loop. Over the Zr controls closed
                # circuits on the atoms around these contours read c or c+a in none (section H.7).
                loop['small_unread'] = dict(interstitials=int(atoms), limit=SMALL_UNREAD, reason='fewer atoms than two layers',
                                            read_as=read_as)
            else:
                continue
            loop['is_significant'] = False
            n += 1
    return n + apply_stretched_outline(cascade)


# A platelet of n interstitials with Burgers vector b has area n*omega/|b|; its shortest outline is the circle of
# that area. Over the 80 counted c and c+a interstitial contours of the Zr controls (HD-005,
# length_per_interstitial.py) 72 lie below 1.7 times that circle (median 1.09); the eight above hold 6 to 13
# interstitials on outlines of 33 to 60 A, in states where the loop has come apart. The owner's decision of
# 11 December: none of these is a loop, down to the one at 1.74.
STRETCHED_OUTLINE = 1.7


def apply_stretched_outline(cascade: Dict) -> int:
    """An interstitial contour read c or c+a, without a composite record, whose outline is longer than
    STRETCHED_OUTLINE times the circle its interstitials can fill is not a loop of that vector: it encloses
    several times the area its atoms account for. It stays in the record as an outline and is not counted
    (``small_unread`` with reason 'outline longer than its atoms can fill'). HCP only. Idempotent."""
    a = cascade.get('lat_param') or cascade.get('latticeConst') or cascade.get('lattice_const')
    c = cascade.get('lat_c') or cascade.get('latticeConstC') or cascade.get('lattice_const_c')
    if cascade.get('structure') != 'hcp' or not a or not c:
        return 0
    a, c = float(a), float(c)
    omega = np.sqrt(3.0) / 4.0 * a * a * c
    n = 0
    for group in (cascade.get('loops') or {}).values():
        for loop in group:
            if (loop.get('hcp_composite_role') == 'member' or loop.get('composite_child') or loop.get('small_unread')
                    or loop.get('dissociated') or (loop.get('composite') or {}).get('segments')
                    or loop.get('loop_type', 'interstitial') != 'interstitial'):
                continue
            atoms, length = loop.get('n_sia'), loop.get('length')
            if not atoms or not length:
                continue
            read_as = loop.get('burgers_type')
            if read_as == 'undetermined' and loop.get('burgers_annotation'):
                from .hcp_family_evidence import contour_class
                read_as = {'c': '<0001>', 'c+a': '1/3<11-23>'}.get(contour_class(loop['burgers_annotation'])['label'], read_as)
            if read_as not in TWO_LAYER:
                continue
            b = c if read_as == '<0001>' else float(np.hypot(a, c))
            circle = 2.0 * float(np.sqrt(np.pi * int(atoms) * omega / b))
            if float(length) > STRETCHED_OUTLINE * circle:
                loop['small_unread'] = dict(interstitials=int(atoms), reason='outline longer than its atoms can fill',
                                            read_as=read_as, length_A=round(float(length), 1), circle_A=round(circle, 1),
                                            limit=STRETCHED_OUTLINE)
                loop['is_significant'] = False
                n += 1
    return n


# Largest angle between an outline's plane and the basal plane for a basal shear outline. <a> loops lie on prism
# planes (90 deg) or pyramidal planes, the shallowest {10-12} at 43 deg from basal for Zr (c/a 1.593); over the Zr
# controls the basal outlines lie within 21 deg and the first outline that circuits read as a lies at 44 deg.
BASAL_SHEAR_DEG = 30.0


def _plane(points, box):
    """Unit normal and area (A^2) of a closed outline, the periodic cell unwrapped along the outline."""
    P = np.asarray(points, float)
    if len(P) < 4 or not np.isfinite(P).all():
        return None, 0.0
    steps = np.diff(P, axis=0)
    box = np.asarray(box, float)
    if box.shape == (3,):
        on = box > 0
        steps[:, on] -= box[on] * np.rint(steps[:, on] / box[on])
    q = np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])
    area = .5 * np.cross(q[:-1], q[1:]).sum(axis=0)
    A = float(np.linalg.norm(area))
    return (area / A if A > 0 else None), A


def apply_basal_shear(cascade: Dict, partials: bool) -> int:
    """An outline read as <a> whose plane lies within BASAL_SHEAR_DEG of the basal plane has its vector in its own
    plane: it encloses shear on a basal plane, not an inserted prism layer. In HCP such an outline is the Shockley
    partial 1/3<10-10> (p) round a basal stacking fault. It is reported as p (``basal_shear``). Over the Zr
    controls, closed circuits on the atoms read p round 16 of 20 such outlines and a round none (section H.7);
    a prismatic <a> loop of the same outline would hold four to six times the interstitials these hold.
    Beside a c or c+a loop of the same cluster it is a partial of that loop (the terraces of a stepped c+a loop:
    c+p on the steps and p on the terraces make c+a): in perfect mode it is shown with its parent and not counted
    by itself (``is_significant`` cleared); in partial mode it is a partial loop naming its parent. Alone it is a
    lone partial loop and counted as p in either mode. Interstitial outlines only: a vacancy contour read as <a>
    in the basal plane is left as it is (nothing measured on it yet). Idempotent. Returns the number of outlines
    read so."""
    if cascade.get('structure') != 'hcp':
        return 0
    box = cascade.get('box')
    n = 0
    for cid, group in (cascade.get('loops') or {}).items():
        parents = [lp for lp in group if lp.get('burgers_type') in TWO_LAYER and lp.get('is_significant', True)
                   and not lp.get('small_unread') and lp.get('hcp_composite_role') != 'member' and not lp.get('composite_child')]
        parent = max(parents, key=lambda lp: float(lp.get('length') or 0.0)) if parents else None
        if parent is None:
            # Partial mode: a dissociated c or c+a loop is not a loop of the result, its pieces carry it
            # (``partial_of``, interface._dissociated_parent); the basal outlines are partials of that same parent.
            given = [lp['partial_of'] for lp in group if (lp.get('partial_of') or {}).get('burgers_type') in TWO_LAYER]
            if given:
                top = max(given, key=lambda po: float(po.get('length') or 0.0))
                parent = dict(burgers_type=top['burgers_type'], length=top.get('length'), loop_index=None,
                              parent=top.get('parent'))
        for loop in group:
            if loop.get('hcp_composite_role') == 'member' or loop.get('composite_child') or loop.get('small_unread'):
                continue
            shear = loop.get('basal_shear')
            if shear is None:
                if (loop.get('burgers_type') != '1/3<11-20>' or loop.get('loop_type', 'interstitial') != 'interstitial'
                        or (loop.get('collective') or {}).get('verdict') == 'not collective'):
                    continue            # vacancy outlines: no evidence yet (a shear outline holds no missing atoms)
                normal, area = _plane(loop.get('points', ()), box)
                if normal is None:
                    continue
                tilt = float(np.degrees(np.arccos(min(1.0, abs(normal[2])))))
                if tilt > BASAL_SHEAR_DEG:
                    continue
                shear = dict(previous=loop['burgers_type'], plane_from_basal_deg=round(tilt, 1), area_A2=round(area, 1),
                             was_significant=bool(loop.get('is_significant', True)))
                loop['burgers_type'] = '1/3<10-10>'
                for key in ('burgers_vector', 'burgers_coeff', 'burgers_magnitude', 'burgers_candidates'):
                    loop.pop(key, None)
                loop['burgers_method'] = 'basal_shear_outline'
            shear.pop('parent', None)
            loop['is_significant'] = shear['was_significant']
            if parent is not None:
                shear['parent'] = dict(burgers_type=parent['burgers_type'], length=float(parent.get('length') or 0.0),
                                       loop_index=parent.get('loop_index'), shown='partials' if partials else 'parent')
                if parent.get('parent'):
                    shear['parent']['partial_of'] = parent['parent']   # the parent named by the partial pieces
                if not partials:
                    loop['is_significant'] = False
            loop['basal_shear'] = shear
            n += 1
    return n
