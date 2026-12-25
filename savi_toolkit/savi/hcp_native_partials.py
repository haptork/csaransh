"""HCP partial-mode records from AnuVikar's native field measurement.

AnuVikar (hcpField.cpp) measures the frame it read: reciprocal-phase spans
(basal 1/3<10-10>, axial c/2 and c/2+p, first-prism 1/2<10-10>), basal I1/I2/E
stacking patches and the single-site disregistry summary, on windows around its
own defect records, and decides acceptance on field quantities only
(``acceptFieldCandidates``). Python assembles those records and traces reciprocal atom-bond circuits
in the local windows acquired around mixed c+a rims.

Each span and stacking patch carries the AnuVikar cluster of the window it was
measured in and, where a loop of that cluster exists, the nearest loop record
(``parent``). The parent identifies the nearest loop in the same cluster. A composite
rim-segment association is recorded separately at the scan resolution.
"""
import os

import numpy as np

_AXIAL_TYPES = {'c/2', 'c/2+p'}
_FAMILY_CLASS = {'c/2': 'half', 'c/2+p': 'half', 'c': 'c', 'c+a': 'c+a'}
_CONVENTION = 'integral of displacement gradient; ideal bond-step closure has opposite sign'


def _field(t):
    keys = ('amplitude_min', 'step_max', 'radii_a', 'support_distance_A')
    out = {k: t[k] for k in keys if k in t}
    out.update(n_points=len(t['points']), support_settings=[[0.5, 0.0], [0.7, 0.0], [0.5, 0.5], [0.7, 0.5]])
    return out


def _check_span(track, unit):
    """Report contiguous stretches with signed two-width and two-radius agreement."""
    samples = track.get('direct_vectors_sixths')
    if samples is None:
        return dict(status='not_measured', stretches=[])
    points = np.asarray(track['points'], float)
    expected = np.rint(6 * np.asarray(track['b']) / unit).astype(int).tolist()
    good = [row.count(expected) >= 2 and all(v is None or v == expected for v in row)
            for row in samples]
    stretches = []
    for run in np.split(np.flatnonzero(good), np.where(np.diff(np.flatnonzero(good)) != 1)[0] + 1):
        if len(run) < 2:
            continue
        path = points[run]
        stretches.append(dict(first_index=int(run[0]), last_index=int(run[-1]), points=path.tolist(),
                              length_A=float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())))
    return dict(status='supported' if stretches else 'unresolved', stretches=stretches,
                radii_a=[1.25, 1.75, 2.25], widths_a=[.5,.7], vectors_sixths=samples)


def _parent_fields(src):
    return dict(cluster_id=src.get('cluster'), cluster_seed_distance_A=src.get('cluster_seed_distance_A'),
                native_window=src.get('window'))


def _scan_summary(native, family):
    cands = native[family]['candidates']
    out = dict(status='evaluated', method='native reciprocal-phase winding (AnuVikar hcpField)',
               consensus_spans=len(cands), records_per_setting=native[family]['records_per_setting'],
               acceptance='field_only', grid_points=native['phase_grid_points_evaluated'] // 4)
    if family == 'basal':
        out['partial_consensus_spans'] = sum(t['kind'] == 'basal_partial' for t in cands)
        out['alias_rule'] = native.get('alias_rule', 'off')
        out['rim_completion_prismatic'] = sum(t['acceptance'] == 'rim_completion_prismatic' for t in cands)
    else:
        out['axial_candidate_spans'] = sum(t['kind'] in _AXIAL_TYPES for t in cands)
        out['candidates'] = [dict(kind=t['kind'], points=t['points'], scan_axis=t['axis'], burgers_vector=t['b'],
                                  winding=t['w'], span_A=t['span_A'], acceptance=t['acceptance'],
                                  **_parent_fields(t)) for t in cands if t['kind'] in _AXIAL_TYPES]
    return out


# (|z| in sixths of c, |b_xy|^2 in (a/6)^2): perfect a, c, c+a; faulted loops whose b differs from
# a lattice vector by a stacking-fault translation: c/2 (E), c/2+p (I1), c+p (I2-type, = c+a-p')
# 'prism' (first-prism 1/2<10-10>) is read from its half-period alias, see _habit_reading
_ENCLOSURE_FAMILY = {(0, 36): 'a', (6, 0): 'c', (6, 36): 'c+a', (3, 0): 'c/2', (3, 12): 'c/2+p', (6, 12): 'c+p'}
_PARTIAL_DIFFERENCE = {(0, 12), (3, 0), (3, 12)}   # p, c/2, c/2+p: one partial of a dissociated rim


def _vector_class(v):
    return abs(int(v[2])), int(v[0])**2 + 3*int(v[1])**2


_CLOSURE_BOUNDS = (2 / 3, 3 / 2)   # measured / expected population of the fitted ellipse (a priori factor 1.5)


_ALIAS_BAND = (0.8, 1.25)   # the alias needs a population that closes with exactly one of the two magnitudes


def _habit_reading(observation, unit=None, prism_tracks=None):
    """Enclosed translation on the habit fitted to the population (native ``habit`` record).

    The same five contours and decoder as the basal disc, placed on the plane of the
    population's two largest principal variances (elliptical rim, semi-axes 2 sigma). Supported
    when the two outer contours give one vector in all eight sectors at both widths, the vector
    is a lattice translation (a, c, c+a) or a faulted-loop vector (c/2, c/2+p, c+p), its component along the
    habit normal has the population's sign (interstitial +, vacancy -, contours traversed
    right-handed about the normal), and every different nonzero inner reading differs from it by
    one partial (p, c/2 or c/2+p): an inner contour that encloses one partial of a dissociated
    rim. Those inner readings are listed with the result. Where the cell repeats are known
    (``unit``: a, √3a, c) the population must also close: the measured net population and the
    number of sites the ellipse would hold, pi ra rb |b.n| / Omega (Omega = a √3a c / 4), agree
    within a factor 1.5. A translation that the population cannot account for stays unresolved."""
    habit = observation.get('habit')
    if not habit:
        return None
    unit = habit.get('unit_A') or (list(unit) if unit is not None else None)
    sectors = habit.get('sector_vectors_sixths') or []
    out = {k: habit[k] for k in ('center_A', 'normal', 'major_axis', 'semi_axes_A', 'radius_A', 'probe_radius_A', 'probe_radius_bound', 'tilt_deg', 'thickness_sd_A')
           if k in habit}
    if unit is not None:
        out['unit_A'] = [float(x) for x in unit]
    covered = sum(len(s) == 5 and all(v is not None for v in s[-2:]) for s in sectors)
    out.update(sector_vectors_sixths=sectors, status='unresolved', sectors_at_outer_radii=covered)
    outer = {tuple(v) for s in sectors for v in s[-2:] if v is not None}
    if len(sectors) != 8 or covered != 8:
        out['reason'] = 'incomplete_outer_coverage'
        return out
    if len(outer) != 1:
        out['reason'] = 'differing_outer_vectors'
        return out
    vector, = outer
    out['outer_vector_sixths'] = list(vector)
    family = _ENCLOSURE_FAMILY.get(_vector_class(vector))
    scale = 1.0
    direction = np.asarray(vector, float) * (1., 3 ** .5, 1.598)
    normal = np.asarray(habit['normal'], float)
    if family is None and _vector_class(vector) == (0, 12) and habit.get('tilt_deg', 0) > 75 and \
            abs(direction @ normal) > .95 * np.linalg.norm(direction):
        # A first-prism 1/2<10-10> translation is 1.5 periods of these reflections; it reads as
        # the a/sqrt3 vector along the same prism normal (the half-period alias that the basal
        # scan also sees on the rim segments of a prismatic loop). Read along the habit normal of
        # a prism-plane habit it is the first-prism partial loop; its length is sqrt3 a/2.
        family, scale = 'prism', 1.5
        out['alias'] = 'half_period_first_prism'
    if family is None:
        out['reason'] = 'no_enclosure_family'
        return out
    sign = 1 if observation['interstitials'] > observation['vacancies'] else -1
    # the sign test needs only the direction: sixths of (a, √3a, c) with c/a = 1.598 (Zr MA3);
    # every accepted family has a component along the normal far from zero
    along = float(direction @ normal)
    if not along * sign > 0:
        out['reason'] = 'translation_sign_or_habit_differs_from_population'
        return out
    def closure(factor):
        u = np.asarray(unit, float)
        b = np.asarray(vector, float) / 6 * u * factor
        expected = np.pi * habit['semi_axes_A'][0] * habit['semi_axes_A'][1] * abs(float(b @ normal)) / (np.prod(u) / 4)
        measured = abs(observation['interstitials'] - observation['vacancies'])
        return dict(measured=int(measured), expected=round(float(expected), 1),
                    ratio=round(float(measured / expected), 3) if expected > 0 else float('inf'))
    if scale != 1.0:
        # The raw reading is the a/sqrt3 alias; the first-prism parent is inferred, never read from
        # the vector alone. Both magnitudes are tested on the same sectors: the population must close
        # with 1/2<10-10> and not with a/sqrt3 (they differ by the factor 1.5), and the native
        # prismatic scan must have an independent local first-prism winding of the same vector in
        # this cluster. Otherwise the reading stays an unresolved alias.
        if unit is None or 'semi_axes_A' not in habit:
            out['reason'] = 'alias_without_cell'
            return out
        prism, partial = closure(1.5), closure(1.0)
        out['population_closure'] = prism
        out['alias_closures'] = dict(first_prism=prism, a_over_sqrt3=partial)
        inside = lambda r: _ALIAS_BAND[0] <= r['ratio'] <= _ALIAS_BAND[1]
        if not (inside(prism) and not inside(partial)):
            out['reason'] = 'alias_ambiguous_or_not_closing'
            return out
        inferred = np.asarray(vector, float) / 6 * np.asarray(unit, float) * scale
        support = habit.get('first_prism_tracks')
        if support is None:
            support = [t['line'] for t in (prism_tracks or [])
                       if str(t['cluster']) == str(observation.get('cluster_id'))
                       and abs(np.dot(t['vector_A'], inferred)) > .95 * np.linalg.norm(t['vector_A']) * np.linalg.norm(inferred)]
        out['first_prism_tracks'] = list(support)
        if not support:
            out['reason'] = 'alias_without_local_first_prism_winding'
            return out
    elif unit is not None and 'semi_axes_A' in habit:
        out['population_closure'] = closure(1.0)
        ratio = out['population_closure']['ratio']
        if not _CLOSURE_BOUNDS[0] <= ratio <= _CLOSURE_BOUNDS[1]:
            out['reason'] = 'population_does_not_close'
            return out
    inner = []
    for j, s in enumerate(sectors):
        for i, v in enumerate(s[:-2]):
            if v is None or not any(v) or tuple(v) == vector:
                continue
            if _vector_class(np.subtract(vector, v)) not in _PARTIAL_DIFFERENCE:
                out['reason'] = 'distinct_inner_translation'
                return out
            inner.append(dict(sector=j, contour=i, vector_sixths=list(v)))
    out.update(status='supported_enclosed_translation', vector_sixths=list(vector), family=family,
               dissociated_inner_readings=inner)
    if scale != 1.0:
        # the measured vector stays the alias (vector_sixths); the inferred parent, apart
        out['inferred_parent'] = dict(
            family='prism', burgers_vector_A=[round(float(x), 4) for x in np.asarray(vector, float) / 6 * np.asarray(unit, float) * scale],
            provenance=['half_period_alias_all_outer_sectors', 'population_closes_with_first_prism_only',
                        'local_first_prism_winding_same_vector_same_cluster'])
    return out


def _parent_winding(field, unit=None):
    """Report net translation around the sampled disc, independently of loop geometry.

    The basal disc decides first (unchanged rule: a full c or c+a of the population's sign).
    Where it is not a basal disc or stays unresolved, a supported reading on the fitted habit
    (``_habit_reading``) supplies the enclosed translation, with ``geometry='fitted_habit'``."""
    raw = field.get('basal_parent_winding')
    if raw is None:
        return dict(status='not_measured', rims=[])
    # accepted first-prism tracks of the native field (only in a fresh measurement; a replay keeps the
    # track support stored with each habit reading)
    cell = unit if unit is not None else field.get('unit')
    prism_tracks = []
    for i, tr in enumerate((field.get('prismatic') or {}).get('tracks', [])):
        if tr.get('acceptance') == 'field_measured' and cell is not None:
            ang = tr['variant'] * np.pi / 3
            prism_tracks.append(dict(line=i, cluster=tr.get('cluster'), vector_A=tr['sign'] * (np.sqrt(3) * cell[0] / 2) *
                                     np.array([-np.sin(ang), np.cos(ang), 0.])))
    rims = []
    for observation in raw['rims']:
        sectors = observation['sector_vectors_sixths']
        # The two outer contours measure net enclosed translation. Smaller
        # contours may miss the core or isolate one branch of a split rim.
        outer = [v for sector in sectors for v in sector[-2:]]
        outer_vectors = {tuple(v) for v in outer if v is not None}
        covered = sum(len(sector) == 5 and all(v is not None for v in sector[-2:]) for sector in sectors)
        rim = {key: observation[key] for key in
               ('cluster_id', 'center_A', 'radius_A', 'vacancies', 'interstitials', 'sector_vectors_sixths',
                'basal_disc', 'habit_ineligible')
               if key in observation}
        rim.update(status='unresolved', sectors_at_outer_radii=covered)
        if observation.get('basal_disc') is False:
            rim['reason'] = 'not_a_basal_disc'
        elif len(sectors) != 8 or covered != 8:
            rim['reason'] = 'incomplete_outer_coverage'
        elif len(outer_vectors) != 1:
            rim['reason'] = 'differing_outer_vectors'
        else:
            vector, = outer_vectors
            x, y, z = vector
            basal = x*x + 3*y*y
            sign = 1 if rim['interstitials'] > rim['vacancies'] else -1
            rim['outer_vector_sixths'] = list(vector)
            inner = {tuple(v) for sector in sectors for v in sector[:-2] if v and any(v)}
            if z != 6*sign or basal not in (0, 36):
                rim['reason'] = 'no_full_parent_translation_of_measured_population'
            elif inner - {vector}:
                rim['reason'] = 'distinct_inner_translation'
            else:
                rim.update(status='supported_enclosed_translation', vector_sixths=list(vector),
                           family='c+a' if basal else 'c', geometry='basal_disc')
        habit = _habit_reading(observation, unit if unit is not None else field.get('unit'), prism_tracks)
        if habit is not None:
            rim['habit'] = habit
            if rim['status'] != 'supported_enclosed_translation' and habit['status'] == 'supported_enclosed_translation':
                rim['basal_reason'] = rim.pop('reason', None)
                rim.update(status='supported_enclosed_translation', vector_sixths=habit['vector_sixths'],
                           family=habit['family'], geometry='fitted_habit')
        rims.append(rim)
    return dict(raw, rims=rims)


_PER_POINT = ('points', 'direct_vectors_sixths', 'amplitude_min', 'step_max', 'radii_a', 'support_distance_A')


def _count_once(cands, box, family, near_A=1.5, min_run=4, min_cos=.98, max_trend=.12, max_offset_A=.6):
    """The scans along x and along y both find the stretches of a curved line that run diagonally: one line,
    two tracks. Each such stretch is kept once.

    Coincidence, seen from track A towards track B (one family, one vector up to sign, different scan axes): a
    run of at least ``min_run`` consecutive points of A, each within ``near_A`` of B (minimum image) with
    tangents agreeing (|cos| >= 0.9), whose median agreement is at least ``min_cos``, whose median offset
    across the line (the part perpendicular to A's tangent) is at most ``max_offset_A``, and whose signed
    offset does not trend along the run (linear slope at most ``max_trend`` per A of arc). Two traces of one
    line differ only by a stagger along it; a crossing fails the alignment and an oblique near-pass at angle t
    trends by sin t (0.17 at 10 deg). On the Zr benchmark 99 % of the runs where the x and y scans trace one
    line have median offset <= 0.43 A and trend <= 0.10.

    Ownership of a coincident run: the track whose scan axis is better aligned with the line over it (mean
    |tangent . axis|; a tie goes to the lower axis). The test runs in both directions of every pair (A towards
    B and B towards A), and a point is given up only when both directions give it to the other track of that
    pair; the drops of all pairs are then combined. Neither the order of the tracks nor the order of the pairs
    enters the result. A track keeps its runs of at least two points (each a track of its own, every per-point
    array sliced alike, with ``counted_once`` provenance: source track, its axis, the kept run, and the given-up
    intervals, each ``dict(first, last, owners)`` with the tracks the points went to; an interval ends where its
    set of owners changes, so a stretch handed to two partners in turn is two intervals, and a point that both
    partners trace lists both); a track with nothing left is dropped. Returns the tracks and the number of points
    given up."""
    def tangents(P):
        n = len(P); T = np.zeros_like(P)
        for i in range(n):
            d = P[min(n - 1, i + 2)] - P[max(0, i - 2)]; d -= box * np.rint(d / box); T[i] = d / max(np.linalg.norm(d), 1e-12)
        return T
    def arc(P):
        d = np.diff(P, axis=0); d -= box * np.rint(d / box); return np.concatenate([[0.], np.cumsum(np.linalg.norm(d, axis=1))])
    P = [np.asarray(t['points'], float) for t in cands]
    T = [tangents(p) if len(p) > 1 else np.zeros_like(p) for p in P]
    S = [arc(p) if len(p) > 1 else np.zeros(len(p)) for p in P]
    def proposals(a, b):
        """seen from a towards b: points a gives up and points b gives up (to the other track of this pair)"""
        da, db = np.zeros(len(P[a]), bool), np.zeros(len(P[b]), bool)
        ta, tb = cands[a], cands[b]
        if len(P[a]) < min_run or len(P[b]) < 2:
            return da, db
        d = P[b][None] - P[a][:, None]; d -= box * np.rint(d / box); dist = np.linalg.norm(d, axis=-1)
        k = dist.argmin(axis=1); dk = dist[np.arange(len(P[a])), k]; v = d[np.arange(len(P[a])), k]
        cos = np.abs(np.einsum('ij,ij->i', T[a], T[b][k]))
        idx = np.flatnonzero((dk < near_A) & (cos >= .9))
        for run in np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1):
            if len(run) < min_run or np.median(cos[run]) < min_cos:
                continue
            tm = T[a][run].mean(axis=0); tm /= max(np.linalg.norm(tm), 1e-12)
            e = np.array([0., 0., 1.]) if abs(tm[2]) < .9 else np.array([1., 0., 0.])
            n1 = np.cross(tm, e); n1 /= np.linalg.norm(n1); n2 = np.cross(tm, n1)
            w = v[run] - np.outer(v[run] @ tm, tm)
            if np.median(np.linalg.norm(w, axis=1)) > max_offset_A:
                continue
            s_run = S[a][run] - S[a][run[0]]
            if np.hypot(np.polyfit(s_run, w @ n1, 1)[0], np.polyfit(s_run, w @ n2, 1)[0]) > max_trend:
                continue
            span = np.arange(k[run].min(), k[run].max() + 1)
            mine = float(np.mean(np.abs(T[a][run, ta['axis']]))); theirs = float(np.mean(np.abs(T[b][span, tb['axis']])))
            if theirs > mine + 1e-9 or (abs(theirs - mine) <= 1e-9 and tb['axis'] < ta['axis']):
                da[run] = True
            else:
                db[span] = True
        return da, db
    drop = [np.zeros(len(p), bool) for p in P]
    owners = [[set() for _ in p] for p in P]
    for i, t in enumerate(cands):
        bi = np.asarray(t['b'], float)
        for j in range(i + 1, len(cands)):
            o = cands[j]
            if family(o) != family(t) or o['axis'] == t['axis']:
                continue
            bo = np.asarray(o['b'], float)
            if min(np.linalg.norm(bi - bo), np.linalg.norm(bi + bo)) > .25:
                continue
            di_ij, dj_ij = proposals(i, j)
            dj_ji, di_ji = proposals(j, i)
            di, dj = di_ij & di_ji, dj_ij & dj_ji          # both directions agree
            drop[i] |= di; drop[j] |= dj
            for x in np.flatnonzero(di):
                owners[i][x].add(j)
            for x in np.flatnonzero(dj):
                owners[j][x].add(i)
    def runs(mask):
        idx = np.flatnonzero(mask)
        return [r for r in np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1) if len(r)]
    def given_up(src, dm):
        out = []
        for r in runs(dm):
            first = r[0]
            for x in r[1:]:
                if owners[src][x] != owners[src][first]:
                    out.append(dict(first=int(first), last=int(x - 1), owners=sorted(owners[src][first])))
                    first = x
            out.append(dict(first=int(first), last=int(r[-1]), owners=sorted(owners[src][first])))
        return out
    out, dropped = [], 0
    for src, (t, dm) in enumerate(zip(cands, drop)):
        dropped += int(dm.sum())
        if not dm.any():
            out.append(t); continue
        given = given_up(src, dm)
        for run in runs(~dm):
            if len(run) < 2:
                continue
            piece = dict(t)
            for key in _PER_POINT:
                if key in t and t[key] is not None and len(t[key]) == len(dm):
                    piece[key] = [t[key][r] for r in run]
            pts = np.asarray(piece['points'], float); ext = pts[-1, t['axis']] - pts[0, t['axis']]
            piece['span_A'] = float(abs(ext - box[t['axis']] * np.rint(ext / box[t['axis']])))
            piece['counted_once'] = dict(source_track=src, source_axis=int(t['axis']), from_points=len(dm),
                                         kept=[int(run[0]), int(run[-1])], given_up=given)
            out.append(piece)
    return out, dropped


def _basal_field_candidates(field):
    """Keep verified pieces from the basal scan. The axial scan can repeat the same track."""
    box = np.asarray(field['lengths'], float)
    origin = np.asarray(field['box_min'], float)
    candidates = []
    missing = 0
    for source, track in enumerate(field['basal']['candidates']):
        if track['kind'] != 'a':
            continue
        verification = _check_span(track, field['unit'])
        if verification['status'] == 'not_measured':
            missing += 1
        for stretch in verification['stretches']:
            points = np.asarray(stretch['points'], float)
            points -= box * np.floor((points.mean(axis=0) - origin) / box)
            candidates.append(dict(points=points.tolist(), b=track['b'], axis=track['axis'], source_track=source,
                                   cluster_id=track.get('cluster'), first_index=stretch['first_index'],
                                   last_index=stretch['last_index'],
                                   vectors_sixths=verification['vectors_sixths'][stretch['first_index']:stretch['last_index']+1]))
    return dict(status='evaluated', verified_candidates=candidates, unverified_tracks=missing,
                radii_a=[1.25, 1.75, 2.25], widths_a=[.5, .7])


def uncovered_basal_spans(cascade, candidates):
    """Count open field spans only where measured geometry leaves a gap of at least 2a."""
    box = np.asarray(cascade.get('box'), float)
    a = cascade.get('lat_param')
    if not candidates or box.shape != (3,) or not np.all(box > 0) or not a or 'loops' not in cascade:
        return []
    verified_partials = cascade.get('hcp_loop_analysis', {}).get('field_verified_partial_spans', [])
    occupied = [(s['points'], False) for s in verified_partials if len(s.get('points', [])) >= 2]
    for group in cascade['loops'].values():
        for loop in group:
            if (loop.get('composite_child') or loop.get('hcp_composite_role') == 'member'
                    or (loop.get('collective') or {}).get('verdict') == 'not collective'):
                continue
            segments = (loop.get('composite') or {}).get('segments', [])
            if segments:
                occupied.extend((s['points'], s.get('closed', False)) for s in segments if len(s.get('points', [])) >= 2)
            elif loop.get('burgers_type') != '||#' and len(loop.get('points', [])) >= 2:
                occupied.append((loop['points'], True))
    spans = []
    counted = []
    # Prefer the longest directly verified stretch when multiple axes see the same line.
    def arc_length(points):
        delta = np.diff(np.asarray(points), axis=0)
        return np.linalg.norm(delta - box*np.rint(delta/box), axis=1)
    ordered = sorted(candidates, key=lambda t: (-arc_length(t['points']).sum(), t['axis'], t['points'][0]))
    for candidate in ordered:
        p = np.asarray(candidate['points'], float)
        delta = np.diff(p, axis=0)
        delta -= box*np.rint(delta/box)
        mid = p[:-1] + delta/2
        lengths = np.linalg.norm(delta, axis=1)
        keep = lengths > 0
        # Every point of a chord lies within half its length of the midpoint.
        # This conservative clearance check includes crossings between saved vertices.
        others = [(pts, False) for source, pts in counted if source != candidate['source_track']]
        for poly, closed in occupied + others:
            keep &= _poly_distance(mid, poly, box, closed) > 2*a + lengths/2
            if not keep.any():
                break
        indices = np.flatnonzero(keep)
        for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1):
            if not len(run):
                continue
            start, end = int(run[0]), int(run[-1])+1
            pts = p[start:end+1].tolist()
            spans.append(dict(closed=False, family='a', burgers_type='1/3<11-20>',
                              burgers_vector=candidate['b'], points=pts, length=float(lengths[run].sum()),
                              cluster_id=candidate['cluster_id'], scan_axis=candidate['axis'],
                              source_track=candidate['source_track'],
                              source_indices=[candidate['first_index']+start, candidate['first_index']+end],
                              evidence='native_grid_consensus_and_direct_two_width_two_radius_winding'))
            counted.append((candidate['source_track'], pts))
    return spans


def analyze_native_partials(cascade, field, lib=None):
    """Assemble ``hcp_partial_analysis`` from the native ``hcp_field`` record."""
    result = dict(requested=True, structure='hcp', status='field_measurement',
                  source='anuvikar_all_single_sites', backend='anuvikar_native',
                  branches=[], partial_branches_extracted=False, partial_content_measured=False)
    cascade['hcp_partial_analysis'] = result
    if not isinstance(field, dict) or field.get('status') != 'evaluated':
        status = field.get('status', 'not_measured') if isinstance(field, dict) else 'not_measured'
        for key in ('phase_scan', 'axial_phase_scan', 'prismatic_phase_scan'):
            result[key] = dict(status=status)
        result['basal_stacking'] = dict(status=status, patches=[])
        result.update(status='unavailable', reason=f'native field {status}')
        return result
    # Atom windows are transient. Saved records retain the measured paths and
    # the original atom row indices of their signed Burgers circuits.
    windows = [(rim['cluster_id'], rim['bond_window'])
               for rim in field.get('basal_parent_winding', {}).get('rims', []) if 'bond_window' in rim]
    result['basal_parent_winding'] = _parent_winding(field)
    result['composite_patches'] = field.get('composite_patches', dict(status='not_measured', clusters=[]))
    box = np.asarray(field['lengths'], float)
    origin = np.asarray(field['box_min'], float)
    unit = np.asarray(field['unit'], float)
    if field.get('all_sites'):
        result.update(field['all_sites'])
    result['native_field'] = dict(
        mode=field['mode'], grid=field.get('grid'), alias_rule=field.get('alias_rule'), windows=field['windows'],
        sampling_origin=field.get('sampling_origin'), sampling_anchor=field.get('sampling_anchor'),
        iterations=field['iterations'], box_grid_points=field['box_grid_points'],
        phase_grid_points_evaluated=field['phase_grid_points_evaluated'],
        prismatic_grid_points_evaluated=field['prismatic_grid_points_evaluated'], margin_A=field['margin_A'],
        timing=field['timing'], seconds=field['seconds'], acceptance='field_only')
    branches = result['branches']
    cascade['hcp_basal_field'] = _basal_field_candidates(field)
    basal = field['basal']['candidates']
    # one line found by two scan axes is kept once (basal and axial tracks; first-prism tracks are scanned along z only)
    accepted, n_basal = _count_once([t for t in basal if t['acceptance'] == 'field_measured'], box, lambda t: 'basal_partial')
    axial, n_axial = _count_once([t for t in field['axial']['candidates'] if t['acceptance'] == 'field_measured'], box, lambda t: t['kind'])
    result['counted_once'] = dict(rule='one track per stretch across scan axes', near_A=1.5,
                                  basal_points_given_up=n_basal, axial_points_given_up=n_axial)
    # the accepted tracks before the trim, so a later rule can be replayed from the record (source_track indexes these)
    result['accepted_tracks_pre_trim'] = dict(
        basal=[{k: v for k, v in t.items() if k != 'acceptance'} for t in basal if t['acceptance'] == 'field_measured'],
        axial=[{k: v for k, v in t.items() if k != 'acceptance'} for t in field['axial']['candidates'] if t['acceptance'] == 'field_measured'])
    # a trimmed piece keeps its counted_once provenance (source_track indexes accepted_tracks_pre_trim)
    def trimmed(t):
        return dict(counted_once=t['counted_once']) if 'counted_once' in t else {}
    for t in accepted:
        branches.append(dict(line_id=len(branches), closed=False, status='field_measured', family='basal_partial',
                             points=t['points'], scan_axis=t['axis'], burgers_type='1/3<10-10>',
                             burgers_vector=t['b'], winding=t['w'], span_A=t['span_A'],
                             burgers_convention=_CONVENTION, field=_field(t), field_verification=_check_span(t, unit),
                             **_parent_fields(t), **trimmed(t)))
    for t in axial:
        branches.append(dict(line_id=len(branches), closed=False, status='field_measured', family=t['kind'],
                             points=t['points'], scan_axis=t['axis'],
                             burgers_type='c/2' if t['w'][:3] == [0, 0, 0] else 'c/2+p',
                             burgers_vector=t['b'], winding=t['w'], span_A=t['span_A'],
                             burgers_convention=_CONVENTION, field=_field(t), field_verification=_check_span(t, unit),
                             **_parent_fields(t), **trimmed(t)))
    prism_spans = []
    for tr in field['prismatic']['tracks']:
        if tr['acceptance'] != 'field_measured':
            continue
        angle = tr['variant'] * np.pi / 3
        vector = tr['sign'] * (np.sqrt(3) * unit[0] / 2) * np.array([-np.sin(angle), np.cos(angle), 0])
        pts = np.asarray(tr['points'], float) + origin
        span = dict(line_id=len(branches), closed=False, status='field_measured', family='prismatic_partial',
                    burgers_type='1/2<10-10>', burgers_vector=vector.tolist(), points=pts.tolist(),
                    line_sense='+z', variant=int(tr['variant']), span_A=float(pts[-1, 2] - pts[0, 2]),
                    field=dict(n_points=len(pts)), **_parent_fields(tr))
        rim = [basal[i] for i in tr.get('rim_completion_candidates', [])]
        if rim:
            # Horizontal parts of this prismatic loop rim, seen by the basal
            # reflections as a half-period (2.801 A = 1.5 registry periods)
            # reading; the half period carries no sign.
            span['rim_completion'] = [dict(
                family='prismatic_partial', measured_via='basal_reflection_half_period', sign=None,
                points=b['points'], rule=b.get('alias_rule'),
                field=dict(_field(b), basal_winding=b['w'], basal_vector=b['b'], scan_axis=b['axis'],
                           span_A=b['span_A'], line_distance_A=b.get('prism_line_distance_A'),
                           plane_distance_A=b.get('prism_plane_distance_A')))
                for b in rim]
        branches.append(span)
        prism_spans.append(span)
    if prism_spans:
        from .hcp_prism_population import annotate_prism_population
        annotate_prism_population(prism_spans, cascade)
    result['bond_circuit_scan'] = dict(version=field.get('partial_bond_windows_version', 0),
                                       windows=len(windows), method='reciprocal_bond_circuits')
    # HD-005 (opt-in with the linked drawing): the paths the tracer followed without a phase witness are kept apart
    # from the lines of the record; the linked network takes them in where they connect to a measured line.
    traced = [] if os.environ.get('SAVI_HCP_PARTIAL_DRAW') == 'network' else None
    if windows:
        from .hcp_bond_partials import reconstruct
        for cluster, window in windows:
            measured = reconstruct(window, box, unit, cluster, traced)
            if not measured:
                continue
            # A phase track traced again on the bond mesh contributes once.
            # Preserve its independently sampled geometry as evidence.
            for prior in list(branches):
                if prior.get('cluster_id') != cluster or prior.get('method') == 'reciprocal_bond_circuits':
                    continue
                b = np.asarray(prior['burgers_vector'])
                for track in measured:
                    other = np.asarray(track['burgers_vector'])
                    if min(np.linalg.norm(b-other),np.linalg.norm(b+other)) > .05*unit[0]:
                        continue
                    if np.max(_poly_distance(prior['points'],track['points'],box,track['closed'])) <= unit[0]:
                        track.setdefault('coincident_phase_tracks', []).append(prior)
                        branches.remove(prior)
                        break
            branches.extend(measured)
        for i, branch in enumerate(branches):
            branch['line_id'] = i
    if traced:
        result['traced_branches'] = traced
    for branch in branches + [seg for b in branches for seg in b.get('rim_completion', [])] + (traced or []):
        span = np.asarray(branch['points'])
        shift = box * np.floor((span.mean(axis=0) - origin) / box)
        branch['points'] = (span - shift).tolist()
        witness = branch.get('phase_witness') or {}     # a traced path carries None
        if 'centre_A' in witness:
            witness['centre_A'] = (np.asarray(witness['centre_A']) - shift).tolist()
        for stretch in branch.get('field_verification', {}).get('stretches', []):
            stretch['points'] = branch['points'][stretch['first_index']:stretch['last_index']+1]
    result['phase_scan'] = _scan_summary(field, 'basal')
    result['axial_phase_scan'] = _scan_summary(field, 'axial')
    for c in result['axial_phase_scan']['candidates']:
        span = np.asarray(c['points'])
        c['points'] = (span - box * np.floor((span.mean(axis=0) - origin) / box)).tolist()
    result['prismatic_phase_scan'] = dict(status='evaluated', stable_tracks=field['prismatic']['stable_tracks'],
                                          variants=field['prismatic']['variants'], acceptance='field_only',
                                          box_origin_A=origin.tolist())
    stacking = dict(field['basal_stacking'])
    parents = stacking.pop('parents', [])
    for patch, parent in zip(stacking.get('patches', []), parents):
        patch.pop('sample_index', None)
        patch['cluster_id'] = parent.get('cluster')
        patch['cluster_seed_distance_A'] = parent.get('cluster_seed_distance_A')
        patch['native_windows'] = parent.get('windows')
    stacking['box_origin_A'] = origin.tolist()
    result['basal_stacking'] = stacking
    result['partial_branches_extracted'] = bool(branches)
    result['partial_content_measured'] = bool(branches)
    return result


# ------------------------------------------------------------ parent links ----
def _poly_distance(points, poly, box, closed):
    from .hcp_prism_population import _distances
    poly = np.asarray(poly, float)
    if closed and len(poly) > 2:
        poly = np.vstack([poly, poly[:1]])
    return _distances(np.asarray(points, float), poly, box)


def link_parents(cascade):
    """Attach each span and stacking patch to the nearest loop of its cluster.

    The parent is the loop of the span's AnuVikar cluster whose contour is
    nearest to the span (median point-to-contour distance, recorded). Loops get
    the reverse lists ``partial_spans`` (line ids) and ``stacking_patches``
    (indices into basal_stacking.patches). Where the parent carries a composite
    whose rim segment class is the span's vector family (half: c/2 and c/2+p;
    c; c+a), the nearest such segment and the span name each other, but only
    when the span lies on it within the scan resolution (largest circle radius
    plus smoothing width). Distances are recorded, never used to accept or
    reject the span itself.
    """
    analysis = cascade.get('hcp_partial_analysis') or {}
    loops = cascade.get('loops') or {}
    box = np.asarray(cascade.get('box'), float)
    if box.shape != (3,):
        return
    order = []
    for cid, items in loops.items():
        for j, lp in enumerate(items):
            order.append((str(cid), j, lp))
    for _, _, lp in order:
        lp.pop('partial_spans', None)
        lp.pop('stacking_patches', None)

    def nearest_loop(cluster, points):
        best = None
        for k, (cid, j, lp) in enumerate(order):
            if cluster is None or cid != str(cluster):
                continue
            contour = np.asarray(lp.get('points', []), float)
            if contour.ndim != 2 or len(contour) == 0:
                continue
            d = float(np.median(_poly_distance(points, contour, box, closed=True)))
            if best is None or d < best[0]:
                best = (d, k, cid, j, lp)
        return best

    for branch in analysis.get('branches', []):
        found = nearest_loop(branch.get('cluster_id'), branch['points'])
        if found is None:
            branch['parent'] = None
            continue
        d, k, cid, j, lp = found
        branch['parent'] = dict(cluster=cid, loop_list_index=k, loop_index=lp.get('loop_index', j),
                                index_in_cluster=j, contour_distance_A=round(d, 3),
                                role='nearest loop in the same cluster')
        lp.setdefault('partial_spans', []).append(branch['line_id'])
        family = _FAMILY_CLASS.get(branch.get('family') if branch.get('family') in _FAMILY_CLASS
                                   else branch.get('burgers_type'))
        composite = lp.get('composite') or {}
        if family and composite.get('segments'):
            best = None
            for si, seg in enumerate(composite['segments']):
                if seg.get('cls') != family or not seg.get('points'):
                    continue
                ds = float(np.median(_poly_distance(branch['points'], seg['points'], box, closed=seg.get('closed', False))))
                if best is None or ds < best[0]:
                    best = (ds, si, seg)
            # The span lies on a segment only within the scan's own resolution:
            # largest circle radius plus smoothing width of the scan that
            # measured it (axial/basal 2.25a + 0.7a; first prism 2.5a + 0.85a).
            a = float(cascade.get('lat_param') or 0)
            bound = (2.5 + 0.85) * a if branch.get('family') == 'prismatic_partial' else (2.25 + 0.7) * a
            if best is not None and best[0] <= bound:
                ds, si, seg = best
                branch['composite_segment'] = dict(composite=composite.get('id'), segment_index=si,
                                                   segment_class=family, segment_name=seg.get('name'),
                                                   distance_A=round(ds, 3), resolution_bound_A=round(bound, 3))
                seg.setdefault('partial_spans', []).append(branch['line_id'])
            elif best is not None:
                branch['nearest_composite_segment_distance_A'] = round(best[0], 3)
    for pi, patch in enumerate((analysis.get('basal_stacking') or {}).get('patches', [])):
        if patch.get('center_xy_A') is None or None in patch.get('center_xy_A', [None]):
            patch['parent'] = None
            continue
        origin = np.asarray((analysis.get('basal_stacking') or {}).get('box_origin_A', [0, 0, 0]), float)
        centre = np.array([*patch['center_xy_A'], patch['z_A']]) + origin
        found = nearest_loop(patch.get('cluster_id'), centre[None, :])
        if found is None:
            patch['parent'] = None
            continue
        d, k, cid, j, lp = found
        patch['parent'] = dict(cluster=cid, loop_list_index=k, loop_index=lp.get('loop_index', j),
                               index_in_cluster=j, contour_distance_A=round(d, 3))
        lp.setdefault('stacking_patches', []).append(pi)
