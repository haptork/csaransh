"""HCP composites: lattice-scale display paths for measured rims and divisions (display only, never counted).

A composite's rim pieces follow one closed outline. They are drawn from one smoothing of that outline, so the pieces
keep their order and share their junctions: the outline is sampled at uniform arc distance and the sub-lattice kinks
are averaged with a periodic Gaussian of width ``spacing`` (the lattice constant a), the rule of the basal axial rim
(``hcp_axial_network.display_path``) applied round a closed outline. A junction moves with the outline and both pieces
that meet there use the moved point. A division keeps its own path, smoothed with both ends pinned; an end within SNAP_TOL of
the outline is put on the drawn rim at the same arc position, so it ends on the drawn rim. The measured ``points`` and
``length`` of every segment stay as they are; the display path goes to ``display_points``. A composite that already
carries display paths (the basal axial rim) is left alone, and a rim whose pieces do not join end to end is smoothed
piece by piece.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

JOIN_TOL = 0.05     # A: rim pieces that meet within this are consecutive pieces of one outline
SNAP_TOL = 2.0      # A: a division end this close to the outline ends on the drawn rim (partition END_SNAP is 1.5)


def _min_image(d, box):
    return d if box is None else d - box * np.round(d / box)


def _unwrap(points, box):
    P = np.asarray(points, float).reshape(-1, 3)
    if box is None or len(P) < 2:
        return P.copy()
    return np.vstack([P[:1], P[:1] + np.cumsum(_min_image(np.diff(P, axis=0), box), axis=0)])


def _pinned(P, start, end, spacing):
    """display_path of an open path after moving its ends to start and end (the shift fades along the arc)."""
    from .hcp_axial_network import display_path
    P = np.asarray(P, float).copy()
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = arc / arc[-1] if arc[-1] > 0 else np.linspace(0, 1, len(P))
    P += np.outer(1 - t, start - P[0]) + np.outer(t, end - P[-1])
    return np.asarray(display_path(P, spacing), float)


def _closed_rim(rims, box):
    """The rim pieces as one closed outline in one periodic image: (path, arc, arc of every junction, offset of every
    piece from its own image), or None when the pieces do not join end to end."""
    pieces, offsets = [], []
    for seg in rims:
        Q = _unwrap(seg['points'], box)
        if pieces:
            Q = Q + (_min_image(Q[0] - pieces[-1][-1], box) - (Q[0] - pieces[-1][-1]))
            if np.linalg.norm(Q[0] - pieces[-1][-1]) > JOIN_TOL:
                return None
        offsets.append(np.asarray(seg['points'][0], float) - Q[0])
        pieces.append(Q)
    if np.linalg.norm(_min_image(pieces[0][0] - pieces[-1][-1], box)) > JOIN_TOL:
        return None
    P = np.vstack([pieces[0]] + [Q[1:] for Q in pieces[1:]])
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    marks, k = [0.0], 0
    for Q in pieces:
        k += len(Q) - 1
        marks.append(float(arc[k]))
    return P, arc, marks, offsets


def smooth_composite(comp, spacing, box=None):
    """Add display_points to the rim pieces and divisions of one exported HCP composite. Returns the number added."""
    segs = [s for s in (comp or {}).get('segments') or [] if len(s.get('points') or []) >= 2]
    if not segs or not spacing or spacing <= 0 or any(s.get('display_points') for s in segs):
        return 0
    box = None if box is None or not np.all(np.asarray(box, float)[:3] > 0) else np.asarray(box, float)[:3]
    rims = [s for s in segs if s.get('role', 'rim') == 'rim']
    divisions = [s for s in segs if s.get('role') == 'division']
    built = _closed_rim(rims, box) if rims else None
    pairs = []                                       # (measured outline point, drawn outline point), one image each
    onto = None                                      # end -> the same arc position on the drawn rim, or None
    if built is not None and built[1][-1] > 0:
        P, arc, marks, offsets = built
        total = float(arc[-1])
        n = max(12, int(np.ceil(3 * total / spacing)))
        station = np.linspace(0, total, n, endpoint=False)
        measured = np.column_stack([np.interp(station, arc, P[:, d]) for d in range(3)])
        smooth = gaussian_filter1d(measured, spacing / (total / n), axis=0, mode='wrap')
        st = np.r_[station, total]
        ext_s, ext_m = np.vstack([smooth, smooth[:1]]), np.vstack([measured, measured[:1]])

        def at(s, E):
            return np.array([np.interp(s, st, E[:, d]) for d in range(3)])

        for seg, a0, a1, off in zip(rims, marks[:-1], marks[1:], offsets):
            inner = station[(station > a0 + 1e-9) & (station < a1 - 1e-9)]
            shown = np.vstack([at(a0, ext_s)] + [at(s, ext_s) for s in inner] + [at(a1, ext_s)]) + off
            true = np.vstack([at(a0, ext_m)] + [at(s, ext_m) for s in inner] + [at(a1, ext_m)]) + off
            seg['display_points'] = np.round(shown, 4).tolist()
            pairs.extend(zip(true, shown))
        d_seg = np.diff(P, axis=0)
        L2 = np.maximum((d_seg ** 2).sum(1), 1e-12)

        def onto(end):
            e = P[0] - _min_image(P[0] - end, box)                       # the end in the outline's image
            t = np.clip(((e - P[:-1]) * d_seg).sum(1) / L2, 0.0, 1.0)
            q = P[:-1] + t[:, None] * d_seg
            k = int(np.argmin(np.linalg.norm(q - e, axis=1)))
            if np.linalg.norm(q[k] - e) > SNAP_TOL:
                return None
            return end + (at(arc[k] + t[k] * np.sqrt(L2[k]), ext_s) - e)
    else:
        from .hcp_axial_network import display_path
        for seg in rims:
            seg['display_points'] = np.round(np.asarray(display_path(_unwrap(seg['points'], box), spacing), float)
                                             + (np.asarray(seg['points'][0], float) - _unwrap(seg['points'], box)[0]), 4).tolist()
            Q = _unwrap(seg['points'], box)
            pairs.extend([(Q[0], np.asarray(seg['display_points'][0])), (Q[-1], np.asarray(seg['display_points'][-1]))])
    true = np.array([t for t, _ in pairs]) if pairs else np.zeros((0, 3))
    move = np.array([s - t for t, s in pairs]) if pairs else np.zeros((0, 3))
    for seg in divisions:
        Q = _unwrap(seg['points'], box)
        ends = []
        for end in (Q[0], Q[-1]):
            moved = onto(end) if onto is not None else None
            if moved is not None:
                ends.append(moved)
            elif onto is None and len(true):
                d = np.linalg.norm(_min_image(true - end, box), axis=1)
                j = int(np.argmin(d))
                ends.append(end + move[j] if d[j] <= SNAP_TOL else end)
            else:
                ends.append(end)
        shown = _pinned(Q, ends[0], ends[1], spacing) + (np.asarray(seg['points'][0], float) - Q[0])
        seg['display_points'] = np.round(shown, 4).tolist()
    return len(rims) + len(divisions)
