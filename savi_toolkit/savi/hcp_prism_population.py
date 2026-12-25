"""Local native surviving-defect counts near measured HCP prism spans.

Counts are exploratory association evidence; they do not assign defect character.
"""

import numpy as np


def _distances(points, polyline, box):
    """Shortest distance to finite minimum-image polyline segments."""
    if not len(points):
        return np.empty(0)
    best = np.full(len(points), np.inf)
    segments = (
        zip(polyline[:-1], polyline[1:])
        if len(polyline) > 1
        else [(polyline[0], polyline[0])]
    )
    for p, q in segments:
        d = q - p
        d -= box * np.rint(d / box)
        r = points - p
        r -= box * np.rint(r / box)
        dd = d @ d
        t = np.clip((r @ d) / dd, 0, 1) if dd else np.zeros(len(points))
        best = np.minimum(best, np.linalg.norm(r - t[:, None] * d, axis=1))
    return best


def annotate_prism_population(spans, cascade):
    """Mutate each span with surviving V/I counts within 2a and 3a of its polyline.

    Counts are number of native surviving records (row[5] == 1), with row[3]
    denoting vacancy (0) or interstitial (1). Non-surviving threshold records
    are excluded. ``net_deficit`` is V - I, not a proof of vacancy loop type.
    The polyline is a local span, not a closed loop: the tube captures only a
    portion of any extended platelet and can include unrelated nearby defects.
    """
    try:
        a = float(cascade["lat_param"])
        box = np.asarray(cascade["box"], float)
        coords = np.asarray([row[:6] for row in cascade["coords"]], float)
        if (
            not np.isfinite(a)
            or a <= 0
            or box.shape != (3,)
            or not np.isfinite(box).all()
            or np.any(box <= 0)
        ):
            raise ValueError("invalid lattice metric")
        if coords.size == 0:
            coords = np.empty((0, 6))
        if (
            coords.ndim != 2
            or coords.shape[1] < 6
            or not np.isfinite(coords[:, :6]).all()
        ):
            raise ValueError("invalid native coordinate rows")
        if np.any(~np.isin(coords[:, 3], [0, 1])) or np.any(
            ~np.isin(coords[:, 5], [0, 1])
        ):
            raise ValueError("invalid native type or survivor flag")
        live = coords[coords[:, 5] == 1]
    except (KeyError, TypeError, ValueError, OverflowError) as e:
        for span in spans:
            span["population"] = {"status": "unresolved", "reason": str(e)}
        return spans
    for span in spans:
        try:
            path = np.asarray(span["points"], float)
            if (
                path.ndim != 2
                or path.shape[1] != 3
                or len(path) == 0
                or not np.isfinite(path).all()
            ):
                raise ValueError("invalid span points")
            dist = _distances(live[:, :3], path, box)
            tubes = []
            for radius in (2.0, 3.0):
                rows = live[dist <= radius * a]
                v = int(np.count_nonzero(rows[:, 3] == 0))
                i = int(np.count_nonzero(rows[:, 3] == 1))
                tubes.append(
                    dict(
                        radius_a=radius, vacancies=v, interstitials=i, net_deficit=v - i
                    )
                )
            span["population"] = dict(
                status="measured",
                source="native_surviving_coords",
                tubes=tubes,
                interpretation="local counts only; vacancy-loop character unresolved",
            )
        except (KeyError, TypeError, ValueError) as e:
            span["population"] = {"status": "unresolved", "reason": str(e)}
    return spans
