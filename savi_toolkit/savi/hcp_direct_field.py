"""HD-006. Reconstruct HCP lines from the local displacement of ordered neighbours.

Input: an unwrapped cloud of positions and a cell metric. Each fit is an
independent affine regression on a star of 12 sites. There is no neighbour
graph traversal, atom identity, winding measurement or imported line. The
incompatible part of the gradient is estimated by spatial differentiation
(Nye density), in a-length units. Lines are a *model* fitted to this noisy
tensor. Conservation is imposed on the model, so closure is not validation.

For fitting we use a screened inverse-distance kernel on signed density.
A segment of tangent dl with step b contributes dl (x) b. Its inner product
with the measured density is obtained by convolution. In the same norm
we subtract its interaction with all lines already fitted and penalise
length. We search over discrete vector flows on a coarse Cartesian grid,
then let the vertices move continuously. Rotating the basal basis gives
three starting points. This is a local search, not a guaranteed optimum.
"""

import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter, map_coordinates
from scipy.signal import fftconvolve
from scipy.sparse import coo_matrix, eye
from scipy.spatial import cKDTree
from scipy.special import erf

from savi.hcp_network_fit import (
    BASIS,
    ROTATION,
    _components,
    _family,
    bend,
    choose,
    compress,
    fieldenergy,
    paths,
    render,
)
from savi.hcp_network_fit import FAMILY as FAMILY
from savi.hcp_network_fit import _samples as _samples

METHOD = "direct_displacement_gradient"
VERSION = "HD-006.1"


def fitting(xyz, gamma):
    # HCP plus the two variants of locally cubic stacking. Relative atom-site displacements.
    if len(xyz) < 13:
        return xyz[:0], np.empty((0, 3, 3)), np.empty(0)
    _, nn = cKDTree(xyz).query(xyz, k=13)
    ij = xyz[nn[:, 1:]] - xyz[:, None]
    x, y, z = ij.transpose(2, 0, 1)
    iz = np.rint(2 * z / gamma)
    # near neighbours, compact set of basal and adjacent-plane registers
    ix = np.rint(x * 2)
    iy = np.rint((y * np.sqrt(12) - ix) / 2) * 2 + ix
    ref = np.stack((ix / 2, iy / np.sqrt(12), iz * gamma / 2), axis=2)
    # class by parity and sum of classes for above & below; preserve 6/3/3
    kind = np.where(iz == 0, (iy % 3 == 0), iy % 3 != 0)
    mask = (
        kind.all(axis=1)
        & (abs(iz).sum(1) == 6)
        & (iz.sum(1) == 0)
        & (np.abs(ix).max(1) <= 2)
        & (np.abs(iy).max(1) <= 3)
    )
    up = (iy * (iz > 0) % 3).sum(1)
    dn = (iy * (iz < 0) % 3).sum(1)
    mask &= ((up == 3) | (up == 6)) & ((dn == 3) | (dn == 6))
    mask &= (np.diff(np.sort(ix * 32 + iy * 4 + iz, axis=1), axis=1) != 0).all(1)
    # Each adjacent plane has the three corners of one triangle. No repeated
    # sites or exchange of opposite stacking variants within that plane.
    mask &= (
        np.where(
            iz == 0,
            3 * ix * ix + iy * iy == 12,
            (3 * ix * ix + iy * iy == 4) & (abs(iz) == 1),
        )
    ).all(1)
    r = ij[mask]
    du = r - ref[mask]
    rt = r.transpose(0, 2, 1)
    gram = rt @ r
    full = np.linalg.det(gram) > 1.0e-8
    fit = np.linalg.solve(gram[full], (rt @ du)[full])
    r, du = r[full], du[full]
    error = np.sqrt(np.sum((r @ fit - du) ** 2, axis=(1, 2)) / 12)
    return xyz[mask][full], fit, error


def field(window, unit, h=0.5, s=0.74, eps=0.12, margin=5):
    a = unit[0]
    gamma = unit[2] / a
    xyz = (np.asarray(window["positions"]) - window["center_A"]) / a
    R = window["radius_A"] / a + margin
    p, g, err = fitting(xyz[np.linalg.norm(xyz, axis=1) < R + 4.5], gamma)
    keep = (err < eps) & (np.linalg.norm(p, axis=1) < R + 2)
    p, g = p[keep], g[keep]
    if len(p) < 13:
        return None
    n = int(np.ceil((R + 3) / h))
    shape = (2 * n + 1,) * 3
    F = np.zeros((10, *shape))
    x = p / h + n
    v = np.column_stack((np.ones(len(g)), g.reshape(-1, 9)))
    for off in np.ndindex(2, 2, 2):
        ijk = x.astype(int) + off
        w = np.prod(1 - abs(x - ijk), axis=1)
        ids = np.ravel_multi_index(ijk.T, shape)
        for k in range(10):
            F[k] += np.bincount(
                ids, weights=w * v[:, k], minlength=np.prod(shape)
            ).reshape(shape)
    F = gaussian_filter(F, (0, s / h, s / h, s / h))
    G = (F[1:] / np.maximum(F[:1], 0.00001)).reshape(3, 3, *shape)
    rho = np.array(
        [
            (
                np.gradient(G[(i + 2) % 3], h, axis=(i + 1) % 3 + 1)
                - np.gradient(G[(i + 1) % 3], h, axis=(i + 2) % 3 + 1)
            )
            for i in range(3)
        ]
    )
    # Ignore surface artefacts from the spatial crop.
    q = (np.arange(-n, n + 1) * h) ** 2
    rho *= q[:, None, None] + q[None, :, None] + q[None, None, :] < (R - 2) ** 2
    # express density in units of the measured basal and axial steps
    rho *= np.array([np.sqrt(3.0), np.sqrt(3.0), 2 / gamma])[None, :, None, None, None]
    return rho, len(p)


def sample(rho, h, step):
    # interpolate filtered spatial derivatives on a coarse graph.
    n = rho.shape[-1] // 2

    a = np.arange(-((n - step) // step) * step, n - step, step) + n
    q = np.stack(np.meshgrid(*[a] * 3, indexing="ij"), axis=-1)
    pts = q.reshape(-1, 3)
    vv, ij = [], []
    for i in range(3):
        raw = rho[i]
        for j in range(3):
            if i != j:
                raw = convolve1d(
                    raw, np.r_[0.5, np.ones(step - 1), 0.5] * h, axis=j + 1
                )
        ids = np.arange(len(pts)).reshape(q.shape[:3])
        src = ids.take(range(len(a) - 1), axis=i).ravel()
        dst = ids.take(range(1, len(a)), axis=i).ravel()
        m = (pts[src] + pts[dst]) // 2
        vv.append(raw[(slice(None),) + tuple(m.T)].T)
        ij.append(np.stack([src, dst], 1))
    return (pts - n) * h, np.vstack(ij), np.vstack(vv)


def potential(rho, h=0.5, s=1.0):
    # convolution kernel for long range density fit
    R = int(np.ceil(10 / h))
    r = np.linalg.norm(np.indices((2 * R + 1,) * 3) - R, axis=0) * h
    r = np.maximum(r, 1.0e-10)
    k = (erf(r / (np.sqrt(2) * s)) - erf(r / (np.sqrt(2) * 6))) / r
    return np.stack(
        [
            fftconvolve(x.astype(np.float32), k.astype(np.float32), "same") * h**3
            for x in rho.reshape(-1, *rho.shape[-3:])
        ]
    ).reshape(rho.shape)


def models(rho, h, step, s, thr=0.09):
    pts, ij, v = sample(rho, h, step)
    st = step * h
    vec = pts[ij[:, 1]] - pts[ij[:, 0]]
    pos = pts[ij].mean(1)
    basis = BASIS
    T = v @ np.linalg.inv(basis)
    keep = np.max(np.abs(T), axis=1) > thr
    active = np.unique(ij[keep])
    keep = np.isin(ij, active).all(1)
    ix = ij[keep]
    pos = pos[keep]
    u = vec[keep] / st
    if len(ix) == 0:
        return None

    pot = potential(rho, h, s)
    gr = np.empty_like(pos)
    for a in range(3):
        idx = u[:, a] > 0
        for b in range(3):
            gr[idx, b] = map_coordinates(
                pot[a, b], pos[idx].T / h + rho.shape[-1] // 2, order=1
            )
    g = gr @ np.linalg.inv(basis)
    z = cKDTree(pos).query_pairs(10, output_type="ndarray")
    z = z[(u[z[:, 0]] == u[z[:, 1]]).all(1)]
    d = np.linalg.norm(pos[z[:, 1]] - pos[z[:, 0]], axis=1)
    smooth = np.hypot(s, st / np.sqrt(12.0))
    weights = (erf(d / (2 * smooth)) - erf(d / np.sqrt(2 * 36 + 2 * s * s))) / d
    M = coo_matrix((weights, z.T), shape=(len(pos),) * 2).tocsr()
    M = (
        M
        + M.T
        + eye(len(pos))
        * (1.0 / smooth - 1.0 / np.sqrt(18 + s * s / 2))
        / np.sqrt(np.pi)
    ) * st
    return pts, ix, M, g, pot


MIN_GAIN = 0.5
MIN_PROJECTION = 0.7


def _support(info, lines, a):
    return (
        -info["score"] * a / sum(l["span_A"] for l in lines),
        info["alignment"] / max(info["model_norm2"], 1.0e-10),
    )


def reconstruct(window, unit, cluster):
    """Fit displacement alone. A fragmented weak fine fit can be one broad core."""
    lines, info = _fit(window, unit, cluster)
    if lines and info["pitch_a"] == 1 and len(lines) > 1:
        gain, projection = _support(info, lines, unit[0])
        if gain < MIN_GAIN or projection < MIN_PROJECTION:
            broad, other = _fit(window, unit, cluster, coarsen=True)
            if broad:
                g, p = _support(other, broad, unit[0])
                if g >= MIN_GAIN and p >= MIN_PROJECTION:
                    other["fine_rejected"] = {
                        "paths": len(lines),
                        "gain_per_a": gain,
                        "projection": projection,
                    }
                    return broad, other
    return lines, info


def _fit(window, unit, cluster, coarsen=False):
    """Fit one spatial window. Return model branches and explicit diagnostics, even on abstention."""
    unit = np.asarray(unit, float)
    center = np.asarray(window["center_A"], float)
    q = np.asarray(window["positions"], float)
    if (
        unit.shape != (3,)
        or not np.isfinite(unit).all()
        or min(unit) <= 0
        or abs(unit[1] / unit[0] - np.sqrt(3)) > 0.01
    ):
        raise ValueError("Expected orthogonal HCP cell (a, sqrt(3)a, c)")
    a = float(unit[0])
    if (
        center.shape != (3,)
        or not np.isfinite(center).all()
        or not np.isfinite(window["radius_A"])
        or window["radius_A"] < 0
    ):
        raise ValueError("Invalid displacement window geometry")
    if not q.size or len(q) < 13:
        return [], {"status": "too_few_atoms"}
    if q.shape != (len(q), 3) or not np.isfinite(q).all():
        raise ValueError("Invalid atom coordinates")
    # Finer sampling for small objects. Keep the largest supported grid bounded.
    radius = window["radius_A"] / a
    if radius > 45:
        return [], {"status": "window_too_large", "radius_a": radius}
    h, step = (0.5, 4) if radius < 18 else (1.0, 2)
    # A 2a graph pitch can leave only one cell across a small slip patch.
    # Refine both the graph and the derivative for these windows.
    fine = radius <= 4.25 and not coarsen
    if fine:
        step = 2
    s = 0.93 if fine else 1.27
    info = {
        "radius_a": round(radius, 4),
        "grid_a": h,
        "pitch_a": h * step,
        "kernel_a": s,
        "atoms": len(q),
        "cluster_id": cluster,
    }
    data = field(window, unit, h=h, s=0.60 if fine else 0.74)
    if data is None:
        return [], dict(info, status="no_registered_region")
    rho, n = data
    peak = np.linalg.norm(rho, axis=(0, 1)).max()
    info.update(fitted_sites=n, peak=float(peak))
    if peak < 0.05:
        return [], dict(info, status="weak_gradient")
    model = models(rho, h, step, s)
    if model is None:
        return [], dict(info, status="no_active_region")
    pts, ix, M, g, pot = model
    best = None
    # Different basal choices and sharing penalties explore compact and split cores.
    for j, join in enumerate([0.40, 0.95, 0.65]):
        mat = np.linalg.matrix_power(ROTATION, j)
        b = choose(ix, M, g @ mat, alpha=0.13, join=join) @ np.linalg.matrix_power(
            ROTATION, (-j) % 3
        )
        keep = (b != 0).any(1)
        if not keep.any():
            continue
        p, ij, b = compress(pts, ix[keep], b[keep])
        for dist in (1.4, 1.05):
            if len(ij) > 1000:
                break
            p = bend(p, ij, b, pot, h, s)
            p, ij, b = compress(p, ij, b, dist)
        if not len(ij) or len(ij) > 1000:
            continue
        if any(_family(vec) is None for vec in b):
            continue
        energy, alignment, self_energy = fieldenergy(p, ij, b, pot, h, s)
        score = (
            energy
            + 0.7 * sum(1 for _ in paths(ij, b))
            + 0.5 * sum(_family(v) in ("2p", "c/2+2p", "c/2+a") for v in b)
        )
        if best is None or score < best[0]:
            best = (score, p, ij, b, j, alignment, self_energy)
    if best is None:
        return [], dict(info, status="no_supported_model")
    score, p, ij, b, j, alignment, self_energy = best
    info.update(
        score=round(float(score), 4),
        alignment=round(float(alignment), 4),
        model_norm2=round(float(self_energy), 4),
        basis_index=j,
    )
    if score >= -5:
        return [], dict(info, status="weak_fit")
    branches = []
    for ids, vec in paths(ij, b):
        points = p[ids] * a + center
        basis = BASIS * np.array([a / np.sqrt(3), a / np.sqrt(3), unit[2] / 2])
        signed = vec @ basis
        kind = _family(vec)
        branches.append(
            {
                "method": METHOD,
                "closed": bool(ids[0] == ids[-1]),
                "cluster_id": cluster,
                "status": "field_reconstructed",
                "family": "basal_partial" if kind == "1/3<10-10>" else kind,
                "points": points.tolist(),
                "burgers_type": kind,
                "burgers_vector": signed.tolist(),
                "span_A": float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
                "burgers_convention": "signed displacement per forward tangent in stored point order",
            }
        )
    return branches, dict(info, status="reconstructed")


def assemble(rows, min_gain=MIN_GAIN, min_projection=MIN_PROJECTION):
    """Select supported fits and suppress duplicate views from overlapping neighbour clouds.

    The fit must improve over zero per unit of line. Its amplitude in the field
    must also be consistent with a resolved lattice step. These are empirical
    gates, recorded for sensitivity analysis. Retain the better fit as a whole.
    """
    branches = []
    diagnostics = []
    placed = []
    for row in sorted(
        rows, key=lambda r: (r["info"].get("score", 0), str(r["cluster"]))
    ):
        lines = row["lines"]
        info = dict(row["info"], cluster_id=row["cluster"])
        diagnostics.append(info)
        if not lines:
            continue
        a = row["unit"][0]
        box = np.asarray(row["box"], float)
        gain, projection = _support(info, lines, a)
        info.update(gain_per_a=gain, projection=projection, candidates=len(lines))
        if gain < min_gain or projection < min_projection:
            info["status"] = "low_support"
            continue
        start = len(branches)
        for group in _components(lines):
            cloud = _samples(group, 0.4 * a, box)
            duplicate = next(
                (
                    cid
                    for cid, tree in placed
                    if cid != row["cluster"]
                    and np.mean(tree.query(cloud)[0] < 1.5 * a) >= 0.6
                ),
                None,
            )
            if duplicate is not None:
                info.setdefault("overlaps", []).append(
                    {"cluster_id": duplicate, "paths": len(group)}
                )
                continue
            placed.append((row["cluster"], cKDTree(cloud, boxsize=box)))
            for line in group:
                branches.append(dict(line, line_id=len(branches)))
        info["accepted"] = len(branches) - start
        if not info["accepted"]:
            info["status"] = "overlapping_window"
    return {
        "source": METHOD,
        "version": VERSION,
        "branches": branches,
        "windows": diagnostics,
        "parameters": {"min_gain": min_gain, "min_projection": min_projection},
        "conservation": "fit_constraint",
    }


def analyze(cascade, native, partial):
    if (
        not isinstance(native, dict)
        or native.get("mode") != "direct_displacement"
        or native.get("status") != "evaluated"
    ):
        raise RuntimeError(
            "Missing direct HCP displacement windows. Check cell geometry and AnuVikar build."
        )
    rows = []
    for region in native["regions"]["rims"]:
        cid = region["cluster_id"]
        window = region["displacement_window"]
        lines, info = reconstruct(window, native["unit"], cid)
        rows.append(
            {
                "lines": lines,
                "info": info,
                "cluster": cid,
                "unit": native["unit"],
                "box": native["lengths"],
            }
        )
    cascade["hcp_direct"] = VERSION
    cascade["hcp_partial_analysis" if partial else "hcp_partial_lines"] = assemble(rows)


def validate(cascade):
    """Reject mixed provenance instead of replaying stored paths or parent probes."""
    entries = [
        cascade[k]
        for k in ("hcp_partial_analysis", "hcp_partial_lines")
        if k in cascade
    ]
    if (
        cascade.get("hcp_direct") != VERSION
        or len(entries) != 1
        or not isinstance(entries[0], dict)
        or not isinstance(entries[0].get("branches"), list)
        or entries[0].get("source") != METHOD
        or entries[0].get("version") != VERSION
        or set(entries[0])
        - {"source", "version", "branches", "windows", "parameters", "conservation"}
        or any(
            b.get("method") != METHOD or b.get("bond_circuits")
            for b in entries[0]["branches"]
        )
        or cascade.get("hcp_basal_field")
        or cascade.get("hcp_field")
        or (cascade.get("hcp_parent_field") or {}).get("envelopes")
        or (cascade.get("hcp_parent_field") or {}).get("objects")
        or (cascade.get("hcp_parent_field") or {}).get("status", "not_measured")
        != "not_measured"
    ):
        raise ValueError(
            "Direct HCP requires a direct-only record. Reprocess from atoms or displacement windows."
        )
    return entries[0]


def networks(cascade):
    return render(validate(cascade), VERSION, METHOD)
