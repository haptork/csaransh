"""Conservative graph and geometric optimisation shared by HCP measurements.

The input to this module is a set of candidate edges and signed scores.
It does not observe atoms. Keep measurement, selection and graph constraints
separate so closure cannot be confused with measured support.
"""

from collections import defaultdict
from itertools import pairwise, product

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import linprog, minimize
from scipy.sparse import bmat, coo_matrix, csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import erf

# Unit coefficients of the two basal partials (120 degrees apart) and the half axial step.
BASIS = np.array([[np.sqrt(3.0) / 2, 0.5, 0], [-np.sqrt(3.0) / 2, 0.5, 0], [0, 0, 1.0]])
ROTATION = np.array([[0, 1, 0], [-1, -1, 0], [0, 0, 1]])
FAMILY = {
    (0, 1): "1/3<10-10>",
    (0, 3): "1/3<11-20>",
    (0, 4): "2p",
    (1, 0): "c/2",
    (1, 1): "c/2+p",
    (1, 3): "c/2+a",
    (1, 4): "c/2+2p",
    (2, 0): "<0001>",
    (2, 1): "c+p",
    (2, 3): "1/3<11-23>",
}


def _family(b):
    i, j, k = b
    return FAMILY.get((abs(k), i * i + j * j - i * j))


def choose(ij, M, g, alpha, join):
    k = len(ij)
    b = np.zeros((k, 3), int)
    if k == 0:
        return b
    nodes, ends = np.unique(ij, return_inverse=True)
    A = coo_matrix(
        (
            np.r_[np.ones(k), -np.ones(k)],
            (ends.reshape(-1, 2).T.ravel(), np.tile(np.arange(k), 2)),
        ),
        shape=(len(nodes), k),
    )
    A = bmat(
        [[A, -A], [csr_matrix(np.ones((1, k))), csr_matrix(np.ones((1, k)))]],
        format="csr",
    )
    for j in (2, 0, 1, 0, 2):
        x = b[:, j]
        if abs(g[:, j]).max() < alpha:
            continue
        for t in range(12):
            grad = M @ x - g[:, j]
            if j < 2:
                grad = grad - 0.5 * (M @ b[:, 1 - j] - g[:, 1 - j])
            n = len(x)
            # price of a new edge
            m = abs(b).sum(1) == 0
            a = (
                np.r_[2 * grad, -2 * grad]
                + alpha * np.r_[abs(x + 1) - abs(x), abs(x - 1) - abs(x)]
                + join * np.tile(m, 2)
            )
            sol = linprog(
                a, A_eq=A, b_eq=np.r_[np.zeros(A.shape[0] - 1), 1], method="highs"
            )
            # The LP proposes a conservative change, normalised to unit
            # total flow. Check integrality and balance before using it.
            if not sol.success:
                break
            dx = sol.x[:n] - sol.x[n:]
            dx = np.sign(dx) * (abs(dx) > 1.0e-7)
            gain = dx @ (2 * grad + M @ dx) + alpha * (abs(x + dx) - abs(x)).sum()
            if np.any(A[: len(nodes), :n] @ dx):
                break
            if gain >= -0.0001:
                break
            if np.any(abs(x + dx) > 2):
                break
            x += dx.astype(int)
    return b


def compress(p, ij, b, tol=1.0):
    ids = np.unique(ij)
    pairs = cKDTree(p[ids]).query_pairs(tol, output_type="ndarray")
    if len(pairs):
        groups = np.arange(len(ids))
        for x, y in pairs[
            np.argsort(
                np.linalg.norm(p[ids[pairs[:, 0]]] - p[ids[pairs[:, 1]]], axis=1)
            )
        ]:
            if groups[x] != groups[y]:
                group = (groups == groups[x]) | (groups == groups[y])
                if cdist(p[ids[group]], p[ids[group]]).max() < tol * 1.4:
                    groups[group] = groups[x]
        _labels, inv = np.unique(groups, return_inverse=True)
        pos = (
            np.stack([np.bincount(inv, weights=val) for val in p[ids].T], axis=1)
            / np.bincount(inv)[:, None]
        )
        e = inv[np.searchsorted(ids, ij)]
        ix, ind = np.unique(np.sort(e, axis=1), axis=0, return_inverse=True)
        bb = np.zeros((len(ix), 3), int)
        np.add.at(bb, ind, b * np.sign(e[:, 1] - e[:, 0])[:, None])
        keep = np.any(bb, axis=1)
        return pos, ix[keep], bb[keep]
    return p[ids], np.searchsorted(ids, ij), b


def bend(p, ij, b, pot, h, s=1.05, reg=0.20, niter=25):
    if not len(ij):
        return p

    W = b @ BASIS
    G = pot
    n = pot.shape[-1] // 2
    gram = W @ W.T

    a, c = ij.T
    dn = np.bincount(ij.ravel(), minlength=len(p))
    ii = np.where(dn == 2)[0]
    nn = np.array(
        [[v for j in ij if i in j for v in j if v != i] for i in ii], int
    ).reshape(-1, 2)
    # avoid folding within cell
    grid = h

    def obj(raw):
        x = raw.reshape(-1, 3)
        dx = x[c] - x[a]
        l = np.sqrt((dx**2).sum(1) + 0.01)
        m = (x[c] + x[a]) * 0.5
        dis = np.maximum(cdist(m, m), 1.0e-6)
        k1 = 1 / (2 * s)
        k2 = 1 / np.sqrt(2 * 36 + 2 * s * s)
        K = (erf(dis * k1) - erf(dis * k2)) / dis
        dK = (
            2
            / np.sqrt(np.pi)
            * (k1 * np.exp(-((dis * k1) ** 2)) - k2 * np.exp(-((dis * k2) ** 2)))
            - K
        ) / dis**2
        dm = np.zeros_like(x)
        A = K * gram
        Q = dx @ dx.T * gram * dK
        cost = (A * (dx @ dx.T)).sum() + reg * l.sum()
        fm = 2 * (m * Q.sum(1)[:, None] - Q @ m)
        fd = 2 * A @ dx + reg * dx / l[:, None]
        f = m / grid + n
        q = np.clip(f.astype(int), 0, 2 * n - 1)
        u = f - q
        for off in product([0, 1], repeat=3):
            w = np.where(off, u, 1 - u)
            wt = np.prod(w, axis=1)
            raw = G[(slice(None), slice(None)) + tuple((q + off).T)]
            value = np.einsum("ijk,kj->ki", raw, W)
            h = (value * dx).sum(1)
            cost -= 2 * wt @ h
            fd -= 2 * wt[:, None] * value
            fm -= (
                2
                / grid
                * h[:, None]
                * w[:, [1, 2, 0]]
                * w[:, [2, 0, 1]]
                * (2 * np.array(off) - 1)
            )
        np.add.at(dm, a, 0.5 * fm - fd)
        np.add.at(dm, c, 0.5 * fm + fd)
        for delta, alpha in [(x[ii] - 0.5 * (x[nn[:, 0]] + x[nn[:, 1]]), 0.14)]:
            cost += alpha * (delta**2).sum()
            dm[ii] += 2 * alpha * delta
            for ns in nn.T:
                np.add.at(dm, ns, -alpha * delta)
        disp = x - p
        cost += 0.055 * (disp**2).sum()
        dm += 0.11 * disp
        return cost, dm.ravel()

    sol = minimize(
        obj,
        p.ravel(),
        method="L-BFGS-B",
        jac=True,
        bounds=list(zip(p.ravel() - 2, p.ravel() + 2)),
        options={"maxiter": niter},
    )
    return sol.x.reshape(-1, 3)


def fieldenergy(p, ij, b, pot, h, s):
    if not len(ij):
        return 0
    # pooled components
    W = b @ BASIS
    m = p[ij].mean(1)
    v = p[ij[:, 1]] - p[ij[:, 0]]
    r = np.maximum(cdist(m, m), 1.0e-8)
    kernel = (erf(r / (2 * s)) - erf(r / np.sqrt(2 * 36 + 2 * s * s))) / r
    term = (kernel * (W @ W.T) * (v @ v.T)).sum()
    g = np.array(
        [
            [map_coordinates(G, m.T / h + pot.shape[-1] // 2, order=1) for G in gg]
            for gg in pot
        ]
    )
    fit = np.einsum("ijk,kj,ki->", g, W, v)
    length = np.linalg.norm(v, axis=1)
    return (
        term
        - 2 * fit
        + 0.20 * length.sum()
        + 0.09 * (length * np.linalg.norm(W, axis=1)).sum(),
        fit,
        term,
    )


def paths(ij, b):
    adj = defaultdict(list)
    for i, (u, v) in enumerate(ij):
        adj[u].append((v, i, 1))
        adj[v].append((u, i, -1))
    seen = set()
    for u in sorted(adj, key=lambda k: len(adj[k]) == 2):
        for v, i, s in adj[u]:
            if i in seen:
                continue
            p = [u, v]
            vec = s * b[i]
            seen.add(i)
            while len(adj[v]) == 2 and v != u:
                w, j, t = next(k for k in adj[v] if k[1] != i)
                if not (b[j] * t == vec).all():
                    raise ValueError("Inconsistent displacement flow")
                i, v = j, w
                seen.add(i)
                p.append(v)
            yield p, vec


def _components(lines):
    """Group touching paths. Never remove one edge from a balanced junction."""
    points = defaultdict(set)
    for i, line in enumerate(lines):
        for end in (0, -1):
            points[tuple(line["points"][end])].add(i)
    seen = set()
    for i in range(len(lines)):
        if i in seen:
            continue
        group = set()
        todo = [i]
        while todo:
            j = todo.pop()
            if j in group:
                continue
            group.add(j)
            for end in (0, -1):
                todo.extend(points[tuple(lines[j]["points"][end])] - group)
        seen.update(group)
        yield [lines[j] for j in sorted(group)]


def _samples(group, step, box):
    samples = []
    for line in group:
        p = np.asarray(line["points"], float)
        for u, v in pairwise(p):
            n = max(1, int(np.ceil(np.linalg.norm(v - u) / step)))
            samples.extend(u + (v - u) * ((np.arange(n) + 0.5) / n)[:, None])
    return np.minimum(np.asarray(samples) % box, np.nextafter(box, 0))


def render(analysis, version, method):
    """Preserve the fitted polylines, signs and exact junctions in the Studio format."""
    groups = defaultdict(list)
    for branch in analysis["branches"]:
        groups[str(branch["cluster_id"])].append(branch)
    out = {}
    for cid, branches in groups.items():
        lines = []
        length = defaultdict(float)
        ends = defaultdict(list)
        nodes = []
        for i, b in enumerate(branches):
            for k in (0, 1):
                ends[tuple(b["points"][-k])].append((i, k))
            size = b["span_A"]
            length[b["burgers_type"]] += size
            lines.append(
                dict(
                    b,
                    index=i,
                    line_ids=[b["line_id"]],
                    also=[],
                    ends=[None, None],
                    length=size,
                    bond_circuits=False,
                    measured_length=0.0,
                    reconstructed_length=size,
                    traced_length=0.0,
                    inferred_length=0.0,
                    inferred=[],
                    end_causes=[None, None],
                )
            )
        free = 0
        for point, incident in ends.items():
            if len(incident) == 2 and incident[0][0] == incident[1][0]:
                continue
            if len(incident) == 1:
                free += 1
                continue
            total = np.zeros(3)
            for i, k in incident:
                lines[i]["ends"][k] = len(nodes)
                total += (1 - 2 * k) * np.asarray(lines[i]["burgers_vector"])
            nodes.append(
                {
                    "index": len(nodes),
                    "point": list(point),
                    "kind": "fitted",
                    "lines": [i for i, k in incident],
                    "residual": total.tolist(),
                    "residual_A": float(np.linalg.norm(total)),
                }
            )
        if free or any(n["residual_A"] > 1.0e-6 for n in nodes):
            raise ValueError("Direct HCP record violates fitted flow conservation")
        out[cid] = {
            "version": version,
            "method": method,
            "lines": lines,
            "nodes": nodes,
            "links": [],
            "length": dict(length),
            "inferred_length": {},
            "traced_length": {},
            "resolved_length": {},
            "fragment_length": {},
            "absorbed": [],
            "left_out": [],
            "free_ends": free,
            "free_end_causes": {},
            "closed_by_measurement": False,
            "conserved_by_fit": True,
        }
    return out
