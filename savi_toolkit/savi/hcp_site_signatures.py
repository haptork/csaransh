#!/usr/bin/env python3
"""Nearest-site displacements of unwrapped atom windows in orthogonal HCP. No atom-pair fitting."""

import ctypes as ct

import numpy as np


def basis(unit):
    return np.asarray(unit) * np.array(
        [[0, 0, 0], [0.5, 0.5, 0], [0, 1 / 3, 0.5], [0.5, 5 / 6, 0.5]]
    )


def assign(x, origin, unit):
    # The union of four rectangular sublattices partitions HCP exactly. Round within
    # each sublattice, then minimise over them. Ties have no unique atom history.
    sub = basis(unit)
    offset = x[:, None, :] - origin - sub
    cells = np.rint(offset / unit)
    du = offset - cells * unit
    d2 = np.einsum("ijk,ijk->ij", du, du)
    i = np.arange(len(x))
    k = d2.argmin(1)
    return du[i, k], np.c_[cells[i, k].astype(int), k]


def register(x, unit, center, radius, margin=5):
    a = unit[0]
    d = np.linalg.norm(x - center, axis=1) / a
    shell = x[(d > radius / a + margin) & (d < radius / a + 9)]
    if len(shell) < 64:
        raise ValueError("insufficient far field")
    # Use deterministic widely separated anchors. Either physical basis layer can
    # be first. Estimate one common translation from far-field residuals.
    shell = shell[np.lexsort((shell[:, 2], shell[:, 1], shell[:, 0]))]
    subset = shell[np.linspace(0, len(shell) - 1, min(1024, len(shell)), dtype=int)]
    shifts = basis(unit)
    choices = []
    for trial in subset[[0, len(subset) // 3, 2 * len(subset) // 3, -1]]:
        for t in shifts[[0, 2]]:
            o = trial - t
            u = assign(subset, o, unit)[0]
            o = o + np.median(u, axis=0)
            score = np.median(np.linalg.norm(assign(subset, o, unit)[0], axis=1))
            choices.append((score, o))
    origin = min(choices, key=lambda x: x[0])[1]
    for i in range(3):
        u, _ = assign(shell, origin, unit)
        origin = origin + np.median(u, axis=0)
    # Canonicalise under full-lattice translations, never independently by layer.
    origin -= unit * np.rint((origin - center) / unit)
    return (
        origin,
        len(shell),
        float(np.median(np.linalg.norm(assign(shell, origin, unit)[0], axis=1))),
    )


def library(path):
    """Bind only the stateless nearest-site and arithmetic jump functions."""
    if path is None:
        return None
    dll = ct.CDLL(str(path))
    if not hasattr(dll, "pyHcpSiteVersion") or dll.pyHcpSiteVersion() != 1:
        raise RuntimeError(
            "HCP site signatures require the AnuVikar site API. Rebuild AnuVikar."
        )
    arr = np.ctypeslib.ndpointer(np.float64, 2, flags="C_CONTIGUOUS")
    i32 = np.ctypeslib.ndpointer(np.int32, 2, flags="C_CONTIGUOUS")
    for func, last in [(dll.pyHcpSiteKeys, i32), (dll.pyHcpSiteJump, arr)]:
        func.argtypes = [ct.c_size_t, arr, ct.c_double, ct.c_double, last]
        func.restype = ct.c_int
    return dll


def native_keys(x, o, unit, lib):
    # AddOffset puts B at (1/2,1/6,1/2). Our A and B names are exchanged.
    # Shift the origin by (0,1/3,1/2) to enumerate exactly the same lattice.
    shift = np.array([0, 2, 3], np.int32)
    a, _, c = unit
    y = np.ascontiguousarray(((x - o) / unit - shift / 6) * [a, a * np.sqrt(3), c])
    if y.ndim != 2 or y.shape[1] != 3:
        raise ValueError("Expected three columns of atomic coordinates")
    out = np.empty(y.shape, np.int32)
    if not lib.pyHcpSiteKeys(len(y), y, float(a), float(c), out):
        raise ValueError("Invalid coordinates for AnuVikar HCP sites")
    cell, rem = np.divmod(out + shift, 6)
    k = rem[:, 0] // 3 + 2 * (rem[:, 2] // 3)
    return np.c_[cell, k]


def population(keys, unit, origin, reach):
    """Enumerate empty sites as well as extra occupants, inside the complete crop."""
    ext = np.ceil(reach / unit + 1).astype(int)
    dims = np.r_[2 * ext + 1, 4]
    keep = (abs(keys[:, :3]) <= ext).all(1)
    idx = np.ravel_multi_index(tuple((keys[keep] + np.r_[ext, 0]).T), tuple(dims))
    count = np.bincount(idx, minlength=dims.prod())
    ix = np.flatnonzero(count != 1)
    key = np.stack(np.unravel_index(ix, dims), axis=-1)
    q = (key[:, :3] - ext) * unit + origin + basis(unit)[key[:, 3]]
    use = np.linalg.norm(q, axis=1) < reach
    return q[use], count[ix[use]] - 1


def prepare(window, unit, lib=None):
    """Keep one reference for every atom, even in multiply occupied cells.

    Internally lengths are measured in a. xyz is relative to the crop centre.
    AnuVikar receives registered coordinates so its lattice and the saved
    coordinate-only path use the same offset.
    """
    a, _, c = unit
    center = np.asarray(window["center_A"], float)
    xyz = (np.asarray(window["positions"], float) - center) / a
    xyz = xyz[np.lexsort(tuple(xyz.T))]
    unit = np.asarray(unit, float) / a
    R = window["radius_A"] / a
    o, n, err = register(xyz, unit, np.zeros(3), R)
    if lib is None:
        keys = assign(xyz, o, unit)[1]
    else:
        keys = native_keys(xyz, o, unit, lib)
    X = o + keys[:, :3] * unit + basis(unit)[keys[:, 3]]
    _, ids, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    q, excess = population(keys, unit, o, R + 2)
    multiple = counts[ids.ravel()]
    return dict(
        x=xyz,
        X=X,
        u=xyz - X,
        keys=keys,
        single=multiple == 1,
        multiple=multiple,
        unit=unit,
        origin=o,
        far=n,
        error=err,
        q=q,
        excess=excess,
        R=R,
        a=a,
        center=center,
        lib=lib,
    )


def layer_jump(z, u, h, lib, band=0.49):
    """FCC Frank +/-1,2,3 layer mean jumps. Wider band for inclined HCP layers."""
    rows = np.ascontiguousarray(np.c_[z, u], float)
    if rows.shape[1] != 4 or not 0 < band <= 0.5 or not np.isfinite(h) or h <= 0:
        raise ValueError("Invalid site jump input")
    out = np.zeros((3, 5))
    if lib is not None:
        if not lib.pyHcpSiteJump(len(rows), rows, float(h), float(band), out):
            raise ValueError("Invalid site jump input")
    else:
        for j in range(3):
            plus, minus = [u[abs(z - k * (j + 1) * h) < h * band] for k in [1, -1]]
            out[j, :2] = [len(plus), len(minus)]
            if len(plus) and len(minus):
                out[j, 2:] = plus.mean(0) - minus.mean(0)
    return out


def profile(f, normal, origin, radius, h, shift=None):
    """Two open faces. Lift a half translation only when independently supported."""
    if shift is None:
        X = f["X"]
        u = f["u"]
        single = f["single"]
    else:
        # On opposite faces choose equivalent sites displaced by +/-b/2.
        # The residual after removing b/2 is used only for registering the site.
        residual, key = assign(f["x"], f["origin"] + shift, f["unit"])
        _, idx, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        single = count[idx.ravel()] == 1
        X = f["x"] - residual
        u = residual + np.sign((X - origin) @ normal)[:, None] * shift
    z = (X - origin) @ normal
    r = np.linalg.norm(X - origin - z[:, None] * normal, axis=1)
    keep = single & (r < radius)
    if shift is None:
        keep &= np.linalg.norm(u, axis=1) < 0.52
    # Align a basal probe to a common ideal layer like the FCC Frank jump.
    if abs(normal[2]) > 1 - 1.0e-9 and np.isclose(h, f["unit"][2] / 2):
        phase = (f["origin"] - origin) @ normal
        z = z - (phase - h * np.rint(phase / h))
    return layer_jump(z[keep], u[keep], h, f["lib"])


def diagnostics(f):
    q, v, R = f["q"], f["excess"], f["R"]
    a = f["a"]
    h = f["unit"][2] / 2
    sign = np.sign(v.sum())
    host = q[v * sign > 0]
    info = dict(
        atoms=len(f["u"]),
        single_sites=int(f["single"].sum()),
        empty_sites=int((v < 0).sum()),
        extra_atoms=int(v[v > 0].sum()),
        net_atoms=int(v.sum()),
        outer_atoms=f["far"],
        outer_residual_A=round(f["error"] * a, 6),
        origin_A=(f["center"] + a * f["origin"]).tolist(),
        implementation="AnuVikar" if f["lib"] is not None else "NumPy",
    )
    records = []
    planes = [np.eye(3)[2]]
    if len(host) >= 4:
        _, vec = np.linalg.eigh(np.cov(host.T))
        normal = vec[:, 0]
        normal *= np.sign(normal[abs(normal).argmax()])
        if abs(normal[2]) < 0.99:
            planes.append(normal)
    for normal in planes:
        dep = profile(f, normal, np.zeros(3), max(1.8, 0.65 * R), h)
        records.append(
            dict(normal=normal.tolist(), spacing_A=h * a, depths=depths(dep, a))
        )
    return dict(
        info,
        jumps=records,
        registry_bands=registry_bands(f),
        lower_net_atoms=int(v[q[:, 2] < 0].sum()),
        upper_net_atoms=int(v[q[:, 2] >= 0].sum()),
    )


def depths(dep, a):
    return [
        dict(
            depth_layers=j + 1,
            positive_samples=int(row[0]),
            negative_samples=int(row[1]),
            jump_A=(row[2:] * a).tolist() if min(row[:2]) > 0 else None,
        )
        for j, row in enumerate(dep)
    ]


def shift_test(f):
    """Rank half-translations using landing accuracy in the inner crystal."""
    x, u, R = f["x"], f["u"], f["R"]
    unit = f["unit"]
    h = unit[2] / 2
    ok = (np.linalg.norm(x[:, :2], axis=1) < min(3.5, max(R * 0.45, 1.1))) & (
        abs(x[:, 2]) < max(1.1, min(2, R * 0.36))
    )
    if ok.sum() < 4:
        return None
    shifts = np.array(
        [[0, 0, h], [0.5, 0, 0], [0.25, unit[1] / 4, 0], [-0.25, unit[1] / 4, 0]]
    )
    shifts = np.vstack([shifts, shifts[0] + shifts[1:]])
    scores = np.array(
        [
            np.linalg.norm(assign(x[ok], f["origin"] + s, unit)[0], axis=1).mean()
            for s in shifts
        ]
    )
    k = scores.argmin()
    return dict(
        shift=shifts[k],
        best=float(scores[k]),
        second=float(np.sort(scores)[1]),
        base=float(np.linalg.norm(u[ok], axis=1).mean()),
        n=int(ok.sum()),
    )


def clear_shift(m):
    """The preferred half-cell registration has a distinct, accurate landing."""
    return (
        m is not None
        and m["best"] <= 0.27
        and m["base"] - m["best"] >= 0.11
        and m["second"] - m["best"] >= 0.04
    )


def contour(f, shift, normal):
    """Fit a crossing of the two site mismatch scores on a plane."""
    from contourpy import contour_generator
    from scipy.ndimage import gaussian_filter, gaussian_filter1d

    x = f["x"]
    u = f["u"]
    R = f["R"]
    d = np.eye(3)[abs(normal).argmin()]
    v = np.cross(normal, d)
    v /= np.linalg.norm(v)
    w = np.cross(normal, v)
    xy = x @ np.stack([v, w]).T
    z = x @ normal
    alt = assign(x, f["origin"] + shift, f["unit"])[0]
    values = np.linalg.norm(u, axis=1) - np.linalg.norm(alt, axis=1)
    grid = 0.2
    n = int(np.ceil((R + 4) / grid))
    depth = np.clip(0.19 * R, 0.65, 1.4)
    weight = np.exp(-0.5 * (z / depth) ** 2)
    k = (abs(z) < depth * 3) & (np.max(abs(xy), axis=1) < R + 3)
    ij = np.floor(xy[k] / grid + n).astype(int)
    fxy = xy[k] / grid + n - ij
    data = np.zeros((2, 2 * n + 1, 2 * n + 1))
    for delta in [[0, 0], [0, 1], [1, 0], [1, 1]]:
        idx = tuple((ij + delta).T)
        a = weight[k] * np.where(delta, fxy, 1 - fxy).prod(1)
        np.add.at(data[0], idx, a * values[k])
        np.add.at(data[1], idx, a)
    val, den = gaussian_filter(data, (0, 0.49 / grid, 0.49 / grid))
    line = np.arange(-n, n + 1) * grid
    z = val / np.maximum(den, 1e-5)
    segments = contour_generator(x=line, y=line, z=z.T).lines(0)

    def area(poly):
        return 0.5 * (poly[:-1, 0] @ poly[1:, 1] - poly[1:, 0] @ poly[:-1, 1])

    segments = [q for q in segments if len(q) >= 6 and np.allclose(q[0], q[-1])]
    if not segments:
        return None
    poly = max(segments, key=lambda q: abs(area(q)))
    if area(poly) < 0:
        poly = poly[::-1]
    lens = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
    n = max(12, int(lens[-1] / 0.75))
    query = np.linspace(0, lens[-1], n, endpoint=False)
    result = gaussian_filter1d(
        np.stack([np.interp(query, lens, co) for co in poly.T], 1),
        0.55,
        axis=0,
        mode="wrap",
    )
    result = np.vstack([result, result[:1]])
    return np.outer(result[:, 0], v) + np.outer(result[:, 1], w), area(result)


def translation_patch(f, info):
    """An alternative to the local jump fit for coherent translated sheets.

    AB exchange can put a perfect axial step on nominally empty and crowded
    sites while the folded jump is almost zero. Test the whole footprint,
    both faces and the independent signed atom budget. Never create a plate
    from a vacancy count alone.
    """
    m = shift_test(f)
    if m is None:
        return None
    stage = dict(
        shift_A=(m["shift"] * f["a"]).tolist(),
        base_a=m["base"],
        residual_a=m["best"],
        runner_up_a=m["second"],
        atoms=m["n"],
    )
    info["midplane"] = stage
    net = info["net_atoms"]
    if abs(net) < 6 or not clear_shift(m):
        return None
    sign = np.sign(net)
    sh = sign * m["shift"]
    h = f["unit"][2] / 2
    # The half-step has two equivalent signs. Resolve the basal sign of c+a
    # with the two-sided shifts of singly occupied sites (use the correlation
    # between basal and axial jumps, preserved on reversal of both).
    if sh[2] != 0:
        normal = np.array([0.0, 0.0, 1.0])
        if np.linalg.norm(sh[:2]) > 0.05:
            pr = profile(f, normal, np.zeros(3), max(1.9, 0.65 * f["R"]), h)
            valid = pr[:, :2].min(1) >= 3
            corr = pr[valid, 4] @ (pr[valid, 2:4] @ sh[:2]) * sign
            if abs(corr) < 0.002:
                return None
            if corr < 0:
                sh[:2] *= -1
    else:
        normal = sh * sign / np.linalg.norm(sh)
    result = contour(f, sh, normal)
    if result is None:
        return None
    p, area = result
    if np.linalg.norm(p.mean(0)) > 0.5 * np.sqrt(area / np.pi):
        return None
    support = area * abs(normal @ sh) * 8 / np.prod(f["unit"])
    stage.update(estimated_atoms=support)
    # A core 0.5a wide gives a radius uncertainty, not unlimited tolerance.
    ratio = np.sqrt(support / abs(net))
    if not 0.74 <= ratio <= 1.23:
        return None
    radius = np.sqrt(area / np.pi)
    jump = profile(f, normal, np.zeros(3), max(0.72 * radius, 1.25), h, sh)
    good = jump[:, :2].min(1) >= 3
    scales = jump[:, 2:] @ sh / (2 * (sh @ sh))
    stage.update(
        lifted_depths=depths(jump, f["a"]), signed_shift_A=(sh * f["a"]).tolist()
    )
    if np.count_nonzero(good & (scales > 0.42) & (scales < 1.38)) < 2:
        return None
    # The sign of a half translation is imposed by the net population. Its
    # return towards the surrounding lattice must be visible away from the sheet.
    outer = profile(
        f, normal, np.zeros(3), max(1.9, 0.7 * radius), max(h, 0.5 * radius)
    )
    witness = outer[:, 2:] @ sh / np.linalg.norm(sh)
    stage.update(outer_jump_a=witness.tolist())
    if not np.any((outer[:, :2].min(1) >= 3) & (witness > 0.04)) and m["best"] > 0.12:
        return None
    # Compare the area to the population without rescaling a measured edge.
    return p, -2 * sh, normal


def basal(v, unit):
    # nearest translation of the ideal triangular net
    cell = unit[:2]
    alt = np.array([[0, 0], [0.5, 0.5]]) * cell
    z = v[..., None, :] - alt
    r = z - cell * np.rint(z / cell)
    return np.take_along_axis(
        r, np.argmin(np.sum(r * r, axis=-1), axis=-1)[..., None, None], axis=-2
    )[..., 0, :]


def _columns(f, rad):
    a, b, c = f["unit"]
    h = c / 2
    p = b / 3
    g = np.arange(-5, 5.001, 1.0)
    xy = np.array(np.meshgrid(g, g)).reshape(2, -1).T * a
    xy = xy[np.linalg.norm(xy, axis=1) < 5 * a]
    z = np.arange(-13.0, 13.01, 0.125) * h
    X = f["X"]
    u = f["u"]
    idx = (np.linalg.norm(X[:, :2], axis=1) < (5 + rad) * a) & (abs(X[:, 2]) < 16 * h)
    x = X[idx]
    u = u[idx]
    t = x[:, 2] + u[:, 2]
    # same-termination ideal-site offset for a local stack of translated layers
    r = u[:, :2].copy()
    r[:, 1] += (f["keys"][idx, 3] >= 2) * p
    G = np.array([[1.0, 1.0], [1.0, -1.0], [0.0, 2.0]]) / f["unit"][:2]
    M = np.exp(2j * np.pi * r @ G.T)
    surf = np.zeros((len(xy), len(z)))
    jumps = np.zeros((len(xy), len(z), 2))
    for j, loc in enumerate(xy):
        # projected displacement weighted around a column of sites
        ss = np.hypot(*(x[:, :2] - loc).T) < rad * a
        w = np.exp(-0.5 * ((t[ss][None, :] - z[:, None]) / (0.18 * h)) ** 2)
        pop = w.sum(1)
        ph = w @ M[ss] / np.maximum(pop[:, None], 0.01)
        # upper plane vs lower plane, one full c apart
        ang = np.angle(ph[16:] * ph[:-16].conj()) / (2 * np.pi)
        # all three reciprocal projections modulo basal lattice
        v = ang[:, :2] @ np.linalg.inv(G[:2].T)
        uv = basal(v, f["unit"])
        conf = np.min(np.abs(ph), axis=1)
        mid = np.arange(8, len(z) - 8)
        weight = (np.minimum.reduce([pop[mid], pop[mid - 8], pop[mid + 8]]) / 8).clip(
            0, 1
        )
        weight *= np.minimum.reduce([conf[mid], conf[mid - 8], conf[mid + 8]])
        raw = (np.linalg.norm(uv, axis=1) / p - 0.50).clip(0, 0.5) * 2
        surf[j, mid] = weight * raw
        jumps[j, mid] = uv
    return xy, z, surf, jumps


def registry_bands(f, rad=1.65):
    """HD-007, measured independently of any graph. Heights relative to crop centre.

    Compare like basal terminations separated by a full c in open cylinders.
    Opposite signs refer to the two registries modulo a basal translation.
    Do not force a line or infer a Burgers sign from these counts.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    _, z, s, v = _columns(f, rad)
    scale = f["a"]
    _, b, c = f["unit"]
    sig = gaussian_filter1d(s.sum(0), 4)
    peaks = find_peaks(sig, distance=14, height=1.0)[0]
    bands = []
    for j in peaks:
        weights = s * np.exp(-0.5 * ((z - z[j]) / (0.5 * c)) ** 2)
        col = np.arange(len(weights))
        i = weights.argmax(1)
        good = weights[col, i] > 0.18
        uv = v[col, i][good]
        p = np.array([0, b / 3])
        if len(uv) < 8:
            continue
        pm = np.linalg.norm(
            basal(uv[:, None, :] - np.array([p, -p]), f["unit"]), axis=2
        )
        fam = pm.argmin(1)
        bands.append(
            {
                "z_A": float(z[j] * scale),
                "strength": float(sig[j]),
                "columns": len(uv),
                "jump_A": float(np.median(np.linalg.norm(uv, axis=1)) * scale),
                "plus": int(sum(fam == 0)),
                "minus": int(sum(fam == 1)),
                "median_error_A": float(np.median(np.min(pm, 1)) * scale),
            }
        )
    return bands
