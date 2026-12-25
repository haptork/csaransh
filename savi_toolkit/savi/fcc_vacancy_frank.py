"""FCC vacancy Frank loops from AnuVikar's Frank jump record (``frank_jump``).

Measurement (AnuVikar, C++ ``frankJump.cpp``): the port of the live toolkit's
``savi/fcc_frank.py`` (``analyze_fcc_frank_field``) onto AnuVikar's in-memory
atoms and their nearest lattice sites. Host = surviving Wigner-Seitz records of
one cluster and one sign, >= 16, forming a thin sheet within 10 deg of a {111}.
When the records of a cluster are no such sheet as a whole, the host is their
largest part that lies on one {111} layer and is connected through nearest
neighbours, if that holds >= 16 (``sub_sheet``): a platelet part-way between
another habit and a {111} sheet. For every host:
for each host the jump J = mean displacement of the {111} layer at +d minus
that at -d (d = 1, 2, 3 layer spacings), at least two depths sampled. Nothing
here reads the atom file.

Quantities per depth (the same as ``fcc_frank.py``): normal jump J.n,
tangential part J - (J.n) n, and ``population_sign_times_normal_fraction`` =
sign * (J.n) / d111 (sign -1 for a vacancy sheet), which is +1 for a Frank
sheet of either sign: a missing {111} layer closes the gap (J.n = -d111), an
extra one opens it (J.n = +d111).

Rule (``fcc_frank.py`` gives no verdict, and no downstream consumer of its
record applies one; thresholds from the controlled validation, see
``diagnostics/fcc/REPORT_FRANKV.md``): a vacancy sheet is a 1/3<111> vacancy
Frank loop when the signed normal fraction at the nearest sampled layer pair
is within NORMAL_TOL of 1, stays >= MIN_FRACTION at every sampled depth (it
decays with depth for a finite loop: 0.95 / 0.83 / 0.73 at 2 nm, 0.97 / 0.89 /
0.83 at 3 nm), and |tangential| / |J.n| <= TANGENT_RATIO_MAX at every depth.
A perfect 1/2<110> content on the same {111} gives a normal fraction of 1 with
a tangential ratio of 1/sqrt2 (a 1/6<112> in plane), so the ratio separates
Frank from perfect content.

Loop: SAVI's ordinary loop contour (stable alpha shape at LOOP_ALPHA, offset
LOOP_INFLATION) of the sheet's records projected on its {111}; b = 1/3<111>
along the normal; loop_type 'vacancy'. Standard loop keys, stored in
``cascade['loops'][cluster]``; ``loop_stats`` recomputed.
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

NORMAL_TOL = 0.25          # |sign * J.n / d111 - 1| at the nearest sampled layer pair
MIN_FRACTION = 0.5         # sign * J.n / d111 at every sampled depth
TANGENT_RATIO_MAX = 0.35   # |J_t| / |J.n|; perfect content on {111}: 0.707
LINE_SOURCE = 'frank_jump'


def depth_quantities(host, a):
    """Per-depth jump quantities, keys as in ``fcc_frank.py``."""
    n = np.asarray(host['normal'], float)
    h = a / np.sqrt(3.0)
    sign = int(host['sign'])
    out = []
    for d in host.get('depths') or []:
        J = np.asarray(d['jump'], float)
        signed = float(J @ n)
        t = J - signed * n
        tm = float(np.linalg.norm(t))
        out.append(dict(depth_layers=int(d['depth_layers']), positive_samples=int(d['positive_samples']),
                        negative_samples=int(d['negative_samples']), jump=J.tolist(),
                        normal_jump=signed, tangential_jump=t.tolist(), tangential_magnitude=tm,
                        tangent_to_normal_ratio=(tm / abs(signed) if abs(signed) > 1e-8 else None),
                        signed_normal_layer_fraction=signed / h,
                        population_sign_times_normal_fraction=sign * signed / h))
    return out


def frank_verdict(host, a):
    """(is_frank, quantities, reason) for one host record."""
    q = depth_quantities(host, a)
    if len(q) < 2:
        return False, q, 'fewer_than_two_depths'
    if abs(q[0]['population_sign_times_normal_fraction'] - 1.0) > NORMAL_TOL:
        return False, q, f"normal_fraction_depth{q[0]['depth_layers']}"
    for d in q:
        if d['population_sign_times_normal_fraction'] < MIN_FRACTION:
            return False, q, f"normal_fraction_depth{d['depth_layers']}"
        r = d['tangent_to_normal_ratio']
        if r is None or r > TANGENT_RATIO_MAX:
            return False, q, f"tangent_ratio_depth{d['depth_layers']}"
    return True, q, 'frank'


def _mi(d, box):
    box = np.asarray(box, float)
    return d - box * np.round(d / np.where(box > 0, box, 1.0)) * (box > 0)


def _loop_record(cascade, host, quantities, alpha_value, inflation_factor, index):
    from .shockley_faults import _planar_contour
    a = float(cascade['lat_param'])
    box = np.asarray(cascade.get('box', [0, 0, 0]), float)
    ids = [int(i) for i in host['coord_indices']]
    P = np.asarray([cascade['coords'][i][:3] for i in ids], float)
    ref = np.asarray(host['center'], float)
    P = ref + _mi(P - ref, box)                       # one contiguous image about the sheet
    n = np.asarray(host['normal'], float)
    n_int = np.rint(n * np.sqrt(3.0)).astype(int)
    c = _planar_contour(P, n, alpha_value, inflation_factor)
    if c is None:
        return None
    R = np.sqrt(c['hull_area'] / np.pi)
    return dict(loop_index=index, coord_indices=ids, points=np.asarray(c['points'], float), orient=3,
                orient_full=n_int, length=c['length'], is_significant=True, loop_type='vacancy',
                line_source=LINE_SOURCE, component_size=len(ids), comp_label=0, n_sia=0,
                hull_area=c['hull_area'], circular_length=float(2 * np.pi * R),
                circular_diameter=float(2 * R), max_diameter=c['max_diameter'],
                contour_diagnostics=c['contour_diagnostics'],
                burgers_type='1/3<111>', burgers_coeff=1.0 / 3.0, burgers_magnitude=float(a / np.sqrt(3.0)),
                burgers_confidence=1.0, burgers_method=LINE_SOURCE, faulted=True,
                habit_plane=dict(indices=tuple(int(x) for x in n_int), family='{111}', type='close-packed',
                                 confidence='high', angle_deviation=float(np.degrees(np.arccos(
                                     min(1.0, host['pca_normal_alignment'])))),
                                 rms_fit_error=float(host['thickness_rms'])),
                projection=dict(source='frank_jump_sheet', reason='single_sign_sheet', normal=n.tolist(),
                                center=P.mean(0).tolist()),
                frank_jump=dict(sign=int(host['sign']), count=len(ids), depths=quantities,
                                **({'sub_sheet': True} if host.get('sub_sheet') else {}),
                                pca_normal_alignment=host['pca_normal_alignment'],
                                thickness_rms=host['thickness_rms'],
                                projected_hull_area=host['projected_hull_area'],
                                radius_quantile_80=host['radius_quantile_80']))


def attach_vacancy_frank(cascade, alpha_value=None, inflation_factor=None):
    """Vacancy Frank loops from ``cascade['frank_jump']`` (in place).

    Adds a loop record per accepted vacancy host to ``cascade['loops'][cluster]``.
    The jump is a measurement of what the sheet holds, so it decides over the line
    stage. A loop of the line stage that lies in the sheet (half or more of its
    own records are the sheet's) is the sheet, or a part of it, read as rows of a
    1/2<110> platelet: it is taken out of the list and noted under ``superseded``.
    A loop that only overlaps the sheet stays in the list as a child of the Frank
    loop (``composite_child``, role 'frank_rim_fragment'). When loops that reach
    beyond the sheet hold most of its records, the host is a part of a larger
    object: no loop is added and the host is only annotated. Writes
    ``cascade['vacancy_frank']``.
    """
    from .contour_geometry import LOOP_ALPHA, LOOP_INFLATION
    fj = cascade.get('frank_jump') or {}
    summ = dict(status=fj.get('status'), n_hosts=0, n_loops=0, hosts=[])
    cascade['vacancy_frank'] = summ
    if str(cascade.get('structure', '')).lower() != 'fcc' or not fj.get('hosts'):
        return summ
    alpha_value = LOOP_ALPHA if alpha_value is None else alpha_value
    inflation_factor = LOOP_INFLATION if inflation_factor is None else inflation_factor
    a = float(cascade['lat_param'])
    loops = cascade.setdefault('loops', {})
    added = False
    for host in fj['hosts']:
        if int(host['sign']) != -1:
            continue
        summ['n_hosts'] += 1
        ok, q, reason = frank_verdict(host, a)
        cid = str(host['cluster'])
        key = next((k for k in loops if str(k) == cid), cid)
        ids = set(int(i) for i in host['coord_indices'])
        clash = [i for i, lp in enumerate(loops.get(key) or [])
                 if ids & set(int(x) for x in (lp.get('coord_indices') or []))]
        shared = set()
        for i in clash:
            shared |= ids & set(int(x) for x in (loops[key][i].get('coord_indices') or []))
        entry = dict(cluster=cid, count=len(ids), verdict=reason, depths=q, existing_loops=clash,
                     existing_share=len(shared) / max(len(ids), 1))
        if host.get('sub_sheet'):
            entry['sub_sheet'] = True
        present = loops.get(key) or []
        own = {i: set(int(x) for x in (present[i].get('coord_indices') or [])) for i in clash}
        inside = [i for i in clash if 2 * len(ids & own[i]) >= len(own[i])]
        beyond = set().union(*[ids & own[i] for i in clash if i not in inside]) if clash else set()
        if ok and 2 * len(beyond) < len(ids):
            index = 1 + max([len(present) - len(inside) - 1] +
                            [int(lp.get('loop_index', -1)) for i, lp in enumerate(present) if i not in inside])
            rec = _loop_record(cascade, host, q, alpha_value, inflation_factor, index)
            if rec is None:
                entry['verdict'] = 'frank_contour_failed'
            else:
                if inside:
                    entry['superseded'] = [dict(burgers_type=str(present[i].get('burgers_type')),
                                                component_size=int(present[i].get('component_size') or 0),
                                                line_source=str(present[i].get('line_source'))) for i in inside]
                    loops[key] = [lp for i, lp in enumerate(present) if i not in inside]
                    clash = [i - sum(w < i for w in inside) for i in clash if i not in inside]
                    entry['existing_loops'] = clash
                loops.setdefault(key, []).append(rec)
                summ['n_loops'] += 1
                entry.update(loop_index=rec['loop_index'], length=rec['length'])
                for i in clash:
                    loops[key][i]['composite_child'] = dict(parent_cluster=cid, parent_loop_index=rec['loop_index'],
                                                            role='frank_rim_fragment')
                added = True
        summ['hosts'].append(entry)
    if added:
        from .interface import analyze_loop_lengths
        cascade['loop_stats'] = analyze_loop_lengths(cascade)
    return summ
