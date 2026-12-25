"""Forward remodelling of a fixed HCP site graph in coordinates measured in a."""

import numpy as np
from scipy.spatial import cKDTree

from savi.hcp_network_fit import BASIS, _family
from savi.hcp_site_signatures import assign, clear_shift, shift_test


def responses(x, lines, f):
    """Signed solid angle in turns of 4π per unit step on each branch."""
    ref = np.array([0.037, -0.069, 0.017])
    X = ref - x
    h = np.linalg.norm(X, axis=1)

    def dot(u, v):
        return np.einsum("ij,ij->i", u, v)

    out = np.empty((len(x), len(lines)))
    for j, line in enumerate(lines):
        p = (np.asarray(line["points"]) - f["center"]) / f["a"] - ref
        prev = X + p[0]
        r = np.sqrt(dot(prev, prev))
        ph = dot(prev, X)
        total = np.zeros(len(x))
        for axis, y in zip(np.cross(p[:-1], p[1:]), p[1:]):
            q = X + y
            s = np.sqrt(dot(q, q))
            qh = dot(q, X)
            den = h * (r * s + dot(prev, q)) + ph * s + qh * r
            total += np.arctan2(X @ axis, den)
            prev, r, ph = q, s, qh
        out[:, j] = total / (2 * np.pi)
    return out


def vectors(lines, f):
    return np.array([line["burgers_vector"] for line in lines]).reshape(-1, 3) / f["a"]


def incidence(lines):
    points = np.asarray([[l["points"][0], l["points"][-1]] for l in lines])
    _, idx = np.unique(points.reshape(-1, 3), axis=0, return_inverse=True)
    m = np.zeros((int(idx.max()) + 1, len(lines)), int)
    i, j = idx.reshape(-1, 2).T
    m[i, np.arange(len(lines))] += 1
    m[j, np.arange(len(lines))] -= 1
    return m


def modes(matrix):
    """Eliminate dependent columns of the vertex balance equations over integers."""
    a = matrix.copy()
    pivots = []
    for j in range(a.shape[1]):
        i = len(pivots)
        nz = np.flatnonzero(a[i:, j])
        if not len(nz):
            continue
        k = i + nz[0]
        a[[i, k]] = a[[k, i]]
        a[i] *= a[i, j]
        multiplier = a[:, j].copy()
        multiplier[i] = 0
        a -= multiplier[:, None] * a[i]
        pivots.append(j)
    for j in range(a.shape[1]):
        if j in pivots:
            continue
        t = np.zeros(a.shape[1], int)
        t[j] = 1
        t[pivots] = -a[: len(pivots), j]
        yield t


def sample(f):
    """Prefer interior sites and keep a repeated ideal key together at the cutoff."""
    d2 = np.sum(f["X"] ** 2, axis=1)
    cutoff = (f["R"] + 3.0) ** 2
    if len(d2) > 4096:
        cutoff = min(cutoff, np.partition(d2, 4095)[4095])
    return np.flatnonzero(d2 <= cutoff)


def groups(f, ids):
    # All occupants of the same ideal site stay together.
    return (f["keys"][ids] @ [13, 7, 11, 17]) % 5


def loss(f, ids, pred, gradient=False):
    _, b, c = f["unit"]
    G = np.array([[2, 0, 0], [1, 3 / b, 0], [1, -3 / b, 0], [0, 0, 2 / c]]) * (
        2 * np.pi
    )
    w = np.array([1 / 3, 1 / 3, 1 / 3, 1])
    angles = (pred - f["u"][ids]) @ G.T
    residual = assign(f["x"][ids] - pred, f["origin"], f["unit"])[0]
    if gradient:
        return (np.sin(angles) * w) @ G - 6 * residual
    return np.c_[(1 - np.cos(angles)) @ w, np.sum(residual**2, axis=1)]


def gains(f, ids, base, test):
    # Report reductions in units of the undeformed residual.
    part = groups(f, ids)
    zero = loss(f, ids, 0.0)
    result = []
    for mask in (part < 3, part == 3):
        result.append(
            (base - test)[mask].sum(0) / np.maximum(zero[mask].sum(0), 1.0e-6)
        )
    return np.array(result)


def family(f, lines, ids, angles):
    scale = BASIS * np.array([1 / np.sqrt(3), 1 / np.sqrt(3), f["unit"][2] / 2])
    b = np.rint(vectors(lines, f) @ np.linalg.inv(scale)).astype(int)
    m = incidence(lines)
    pred = angles @ (b @ scale)
    base = loss(f, ids, pred)
    train = groups(f, ids) < 3
    choices = []
    for t in modes(m):
        affected = np.flatnonzero(t)
        weights = angles[train] @ t
        for step in [[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1]]:
            for sign in [1, -1]:
                delta = np.array(step) * sign
                new = b + np.outer(t, delta)
                names = [_family(new[j]) for j in affected]
                if any(name is None or "2p" in name for name in names):
                    continue
                update = pred[train] + np.outer(weights, delta @ scale)
                reduction = (base[train] - loss(f, ids[train], update)).sum(0)
                if min(reduction) > 0:
                    choices.append((reduction @ [1, 3], new, affected, names))
    if not choices:
        return None
    _, new, affected, names = max(choices, key=lambda v: v[0])
    updated = lines.copy()
    for j, name in zip(affected, names):
        updated[j] = dict(
            lines[j],
            burgers_type=name,
            family="basal_partial" if name == "1/3<10-10>" else name,
            burgers_vector=(f["a"] * (new[j] @ scale)).tolist(),
        )
    return updated, dict(
        branches=affected.tolist(),
        before=[lines[j]["burgers_type"] for j in affected],
        after=names,
    )


def vertex_gradient(x, points, edges, forces):
    """Pull displacement derivatives back to movable line vertices.

    The swept facet of a directed edge contributes (v × u) / (4π)
    times the integral of its endpoint shape function over distance cubed.
    Shared fan sides cancel at balanced vertices. Floor near-core distances
    only in this proposal, always evaluate actual changes with exact angles.
    """
    grad = np.zeros_like(points)
    for (i, j), force in zip(edges, forces):
        u, v = points[i] - x, points[j] - x
        r = np.linalg.norm(u, axis=1)
        s = np.linalg.norm(v, axis=1)
        den = r * s + np.einsum("ij,ij->i", u, v)
        h = force / (4 * np.pi * np.maximum(den, 0.02))
        cross = np.cross(v, u)
        grad[i] += (h / np.maximum(r, 0.1)) @ cross
        grad[j] += (h / np.maximum(s, 0.1)) @ cross
    return grad


def geometry(f, lines, ids, angles):
    train = groups(f, ids) < 3
    pred = angles @ vectors(lines, f)
    force = loss(f, ids[train], pred[train], True)
    paths = [l["points"] for l in lines]
    p, index = np.unique(np.vstack(paths), axis=0, return_inverse=True)
    ix = np.split(index.ravel(), np.cumsum([len(q) for q in paths])[:-1])
    edges = np.vstack([np.c_[idx[:-1], idx[1:]] for idx in ix])
    coords = (p - f["center"]) / f["a"]
    forces = np.repeat(vectors(lines, f) @ force.T, [len(q) - 1 for q in paths], axis=0)
    g = vertex_gradient(f["x"][ids[train]], coords, edges, forces)
    # Smooth the motion, keeping shared junctions identical.
    i, j = edges.T
    for _ in range(2):
        h = g.copy() * 2
        np.add.at(h, i, g[j])
        np.add.at(h, j, g[i])
        g = h / (2 + np.bincount(edges.ravel()))[:, None]
    move = -g / (2.0 + np.linalg.norm(g, axis=1)[:, None]) * 0.42
    updated = []
    for line, idx in zip(lines, ix):
        points = (p + f["a"] * move)[idx]
        length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        updated.append(dict(line, points=points.tolist(), span_A=length))
    return updated, dict(max_move_a=float(np.linalg.norm(move, axis=1).max()))


def axial_shape(theta, radius, azimuth, distance, land, group, h, offsets):
    """Test two independently shaped rims on the observed layer landings.

    Zeroth, first and second angular harmonics allow different radii, centres
    and ellipticities. A fit to one set of ideal keys must also improve the
    other. Retain non-elliptic parent offsets if a smooth fit loses evidence.
    """
    from scipy.optimize import least_squares

    def design(t):
        return np.column_stack(
            (np.ones_like(t), np.cos(t), np.sin(t), np.cos(2 * t), np.sin(2 * t))
        )

    features = design(azimuth)

    def errors(r):
        phases = np.arctan2(r - distance[:, None], h * 0.5)
        return (land + np.cos(phases.sum(axis=1))) ** 2

    seed = np.interp(azimuth, theta, radius, period=2 * np.pi)[:, None] + offsets
    fit = group == 0

    def residual(v):
        phases = np.arctan2(
            features[fit] @ v.reshape(5, 2) - distance[fit, None], h * 0.5
        )
        return land[fit] + np.cos(phases.sum(axis=1))

    initial = np.zeros((5, 2))
    initial[0] = np.median(radius) + offsets
    sol = least_squares(residual, initial.ravel(), max_nfev=30)
    coeff = sol.x.reshape(5, 2)
    phi = np.linspace(0, 2 * np.pi * np.sign(theta[-1] - theta[0]), max(49, len(theta)))
    rims = design(phi) @ coeff
    before = np.bincount(group, weights=errors(seed))
    after = np.bincount(group, weights=errors(features @ coeff))
    improvement = 1 - after / np.maximum(before, 1.0e-9)
    if (
        not sol.success
        or min(improvement) < 0.03
        or rims.min() < 1.1
        or np.min(rims[:, 0] - rims[:, 1]) < 1.4
        or np.max(rims[:, 0] - rims[:, 1]) > 6.2
    ):
        return None
    coords = (
        rims[:, :, None]
        * np.c_[np.cos(phi), np.sin(phi), np.zeros_like(phi)][:, None, :]
    )
    coords[-1] = coords[0]
    return coords, dict(
        landing_reduction=improvement.tolist(), mean_radii_a=coeff[0].tolist()
    )


def inward(f, line, ratio):
    """One bounded reduction of an isolated overfilled rim, never match its area by fiat."""
    p = np.asarray(line["points"])
    centre = p[:-1].mean(0)
    radius = np.max(np.linalg.norm(p - centre, axis=1)) / f["a"]
    if radius < 1.25 or radius * (1 - 1 / np.sqrt(ratio)) < 0.16:
        return None
    scale = 1 - 0.25 / radius
    coords = centre + (p - centre) * scale
    return dict(line, points=coords.tolist(), span_A=line["span_A"] * scale)


def promotion_component(details):
    """Which component is being enlarged across one axial sheet?"""
    pairs = set(zip(details["before"], details["after"]))
    if pairs and pairs <= {("c/2", "<0001>"), ("c/2+p", "c+p")}:
        return "axial"
    mixed = ("c/2+p", "c/2+a")
    if mixed in pairs and pairs <= {mixed, ("1/3<10-10>", "1/3<11-20>")}:
        return "basal"


def local_step(f, lines, trial, details):
    """Check an axial sheet before promoting its axial or basal component.

    A missing layer can alias a full vacancy step as a half step. Only
    test excess material. Leave unrelated or ambiguous proposals alone.
    """
    component = promotion_component(details)
    if component is None or f["excess"].sum() <= 0:
        return None
    # The short-period axial phase aliases A/B exchange. Keep the
    # whole-site fit if the core resolves a translated basis directly.
    if component == "axial" and clear_shift(shift_test(f)):
        return None
    ids = details["branches"]
    old = vectors(lines, f)[ids]
    new = vectors(trial, f)[ids]
    _, y, c = f["unit"]
    if component == "axial":
        g = np.array([[0, 0, 2 / c]])
    else:
        g = np.array([[2, 0, 0], [1, 3 / y, 0], [1, -3 / y, 0]])
    # Orient the affected paths as a single cut. Only compare uniform
    # projections around it, including at junctions.
    delta = new - old
    signs = np.sign(delta @ delta[0])
    steps = np.rint(np.stack((old, new)) @ g.T) * signs[None, :, None]
    if not np.all(steps == steps[:, :1]) or np.any(incidence(lines)[:, ids] @ signs):
        return None
    paths = [(np.asarray(lines[i]["points"]) - f["center"]) / f["a"] for i in ids]
    points = np.vstack(paths)
    center = (points.max(0) + points.min(0)) / 2
    area = sum(
        s * np.cross(p[:-1] - center, p[1:] - center).sum(0)
        for s, p in zip(signs, paths)
    ) / 2
    size = np.linalg.norm(area)
    if size < np.pi:
        return None
    axis = -area / size
    # Sample open transects through the inner disc. Distances are in a.
    v, w = np.linalg.svd(axis[None])[2][1:]
    i, j = np.mgrid[-4:5, -4:5]
    radius = min(2.0, 0.75 * np.sqrt(size / np.pi))
    xy = np.stack([i, j], axis=-1)[i*i + j*j <= 16] * (radius / 4)
    mid = center + xy @ np.array([v, w])
    rays = mid + np.linspace(-6, 6, 41)[:, None, None] * axis
    distances = cKDTree(rays.reshape(-1, 3)).sparse_distance_matrix(
        cKDTree(f["x"]), 1.8, output_type="coo_matrix"
    ).tocsr()
    phase = np.exp(2j * np.pi * (f["u"] @ g.T))
    # Require agreement at two spatial resolutions. Each projection has
    # its own coherence mask, since the fading of one lattice harmonic
    # need not erase either of the other two.
    checks = []
    for width in (0.5, 0.6):
        weights = distances.copy()
        weights.data = np.exp(-0.5 * (weights.data / width) ** 2)
        local = (weights @ phase) / np.maximum(np.asarray(weights.sum(1)), 1.0e-12)
        local = local.reshape(len(rays), len(xy), -1)
        angle = np.unwrap(np.angle(local), axis=0)
        turns = np.rint((angle[0] - angle[-1]) / (2 * np.pi))
        good = abs(local).min(axis=0) >= 0.2
        matches = (good & (turns == steps[:, :1])).sum(axis=1)
        # At least a quarter of the cut must give the same signed step
        # and at least twice as many votes as all other steps combined.
        supported = (4 * matches >= len(xy)) & (3 * matches >= 2 * good.sum(0))
        prefer_seed = (
            supported[0].sum() >= min(2, len(g))
            and not np.any(supported[1] & ~supported[0])
        )
        checks.append(dict(
            width_a=width,
            coherent=good.sum(0).tolist(),
            matches=matches.tolist(),
            prefer_seed=bool(prefer_seed),
        ))
    return dict(
        component=component,
        rays=len(xy),
        checks=checks,
        veto=all(t["prefer_seed"] for t in checks),
        before=details["before"],
        proposed=details["after"],
    )
