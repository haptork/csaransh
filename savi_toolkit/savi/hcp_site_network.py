"""HD-015. HCP networks fitted to ideal-site displacement jumps.

Each atom has a single reference X in one registered crystal, including
sites with more than one occupant. Use separated open face pairs and compare
whole and partial translations. Candidate geometry is checked against the
individual site offsets and the signed excess population. A closed graph is
a modelling constraint. No circulation, neighbour registration or density
measurement is used.
"""

from itertools import product

import numpy as np
from scipy.fft import irfftn, next_fast_len, rfftn
from scipy.ndimage import convolve1d, gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix, eye
from scipy.spatial import cKDTree
from scipy.special import erf

from savi import hcp_site_refinement as refinement
from savi.hcp_network_fit import (
    BASIS,
    FAMILY,
    ROTATION,
    _components,
    _family,
    _samples,
    bend,
    choose,
    compress,
    fieldenergy,
    paths,
    render,
)
from savi.hcp_site_signatures import (
    assign,
    basis,
    diagnostics,
    library,
    prepare,
    translation_patch,
)

METHOD = "ideal_site_displacement"
VERSION = "HD-015.1"
SITE_VERSIONS = ("HD-008.1", "HD-009.1", "HD-010.1", VERSION)


def deposit(q, w, n, h, width):
    K = 2 * n + 1
    y = q / h + n
    ii = np.floor(y).astype(int)
    frac = y - ii
    good = ((ii >= 0) & (ii < K - 1)).all(1)
    ii = ii[good]
    frac = frac[good]
    w = w[good]
    out = np.zeros((len(w[0]), K**3))
    for shift in product([0, 1], repeat=3):
        ij = (ii + shift) @ [K * K, K, 1]
        wt = np.prod(np.where(shift, frac, 1 - frac), axis=1)
        for k, a in enumerate(w.T):
            out[k] += np.bincount(ij, wt * a, minlength=K**3)
    return gaussian_filter(out.reshape(-1, K, K, K), sigma=[0] + [width / h] * 3)


def jump_faces(f, h):
    """Measure open, parallel faces at three separations.

    Each projection is a periodic encoding of u, so two occupied sites on
    opposite sides of a nearest-site boundary can still agree. The first four
    probes share the p and c/2 translations. The remaining six compare A and
    B terminations in the full unit cell. They retain a known ideal basis
    phase for each occupant. No phases are accumulated along a path.
    """
    R = f["R"] + 3
    n = int(np.ceil((R + 4) / h))
    q = f["X"] + f["u"]
    _, width, gamma = f["unit"]
    short = np.array(
        [[2, 0, 0], [1, 3 / width, 0], [1, -3 / width, 0], [0, 0, 2 / gamma]]
    )
    long = np.array(
        [
            [x, y / width, j / gamma]
            for x, y in [(1, 1), (1, -1), (0, 2)]
            for j in [1, -1]
        ]
    )
    phase = f["u"] @ short.T
    rel = f["u"] + basis(f["unit"])[f["keys"][:, 3]]
    t = np.column_stack((phase, rel @ long.T)) * 2 * np.pi
    wt = f["multiple"] ** (-0.5)
    v = deposit(
        q, np.c_[np.cos(t), np.sin(t), np.ones(len(q))] * wt[:, None], n, h, 0.55
    )
    A = ((v[:10] + 1j * v[10:20]) / np.maximum(v[20], 0.01)).astype(np.complex64)
    del v
    scale = np.array([np.sqrt(3), np.sqrt(3), 2 / gamma])
    mat = np.vstack([np.linalg.pinv(short.T), np.linalg.pinv(long.T)]) * scale
    J = np.zeros((2, 3, 3, *A.shape[1:]), np.float32)
    # The two end means and their spacing are independent in every comparison.
    # Divide by face spacing to compare to the same unit segment template.
    for j in range(3):
        for sep, coeff in ((1, 0.5), (2, 0.325), (3, 0.175)):
            prod = np.roll(A, -((sep + 1) // 2), axis=j + 1) * np.roll(
                A.conj(), sep // 2, axis=j + 1
            )
            reliability = np.clip(abs(prod) / 0.6, 0, 1) ** 0.45
            shifts = np.angle(prod) * reliability * (coeff / (2 * np.pi * sep * h))
            if sep % 2:
                shifts = (shifts + np.roll(shifts, 1, axis=j + 1)) * 0.5
            for k, part in enumerate([slice(None, 4), slice(4, None)]):
                J[k, j] += np.einsum(
                    "q...,qv->v...", shifts[part], mat[part], optimize=True
                )
    co = (h * (np.arange(2 * n + 1) - n)) ** 2
    rr = np.sqrt(co[:, None, None] + co[None, :, None] + co[None, None, :])
    J *= np.clip(R + 2 - rr, 0, 1)
    return J


def correlate(J, h, s, screen=6):
    """Match face jumps to the response of a trial segment on the grid.

    For trial vector b and oriented length dl the open-face response is
    proportional to b times the projection of dl cross r on the face normal.
    Use two radial scales to suppress remote sources. FFT accelerates the
    template comparison. Padding prevents periodic copies of the crop.
    """
    n = J.shape[-1] // 2
    r = int(np.ceil(min(2 * n, 13 / h)))
    x = np.arange(-r, r + 1) * h
    R = np.sqrt(
        x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2
    ).clip(1e-6)

    def ker(w):
        return (
            erf(R / (np.sqrt(2) * w))
            - np.sqrt(2 / np.pi) * R / w * np.exp(-0.5 * (R / w) ** 2)
        ) / R**3

    k = (ker(s) - ker(screen)) * (-(h**3))
    k *= np.clip(r - R / h, 0, 1)
    m = next_fast_len(2 * n + 1 + r, True)
    axes = tuple(range(3))

    def ft(v):
        return rfftn(v.astype("f"), s=(m,) * 3, axes=axes)

    ks = [k * x.reshape([len(x) if i == j else 1 for j in axes]) for i in axes]
    ks = [ft(np.roll(np.pad(v, [(0, m - len(x))] * 3), -r, axis=axes)) for v in ks]
    out = np.empty_like(J)
    for b in axes:
        g = [ft(J[j, b]) for j in axes]
        for i in axes:
            j = (i + 1) % 3
            l = (i + 2) % 3
            out[i, b] = irfftn(ks[j] * g[l] - ks[l] * g[j], s=(m,) * 3)[
                : 2 * n + 1, : 2 * n + 1, : 2 * n + 1
            ]
    return out


def sample(local, h, step):
    # Gather the short-range template support on candidate edges.
    n = local.shape[-1] // 2

    a = np.arange(-((n - step) // step) * step, n - step, step) + n
    q = np.stack(np.meshgrid(*[a] * 3, indexing="ij"), axis=-1)
    pts = q.reshape(-1, 3)
    vv, ij = [], []
    for i in range(3):
        raw = local[i]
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


def models(J, h, step, s):
    short = correlate(J, h, np.hypot(0.52, 0.24 * step * h), 1.4)
    pts, ij, v = sample(short, h, step)
    thr = 0.09 * (step * h) ** 2 / 0.55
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
    if len(ix) == 0 or len(ix) > 4500:
        return None

    pot = correlate(J, h, s)
    gr = np.empty_like(pos)
    for a in range(3):
        idx = u[:, a] > 0
        for b in range(3):
            gr[idx, b] = map_coordinates(
                pot[a, b], pos[idx].T / h + J.shape[-1] // 2, order=1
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


def solve(f, J, h, cluster):
    a = f["a"]
    center = f["center"]
    unit = f["unit"] * a
    fine = f["R"] <= 4.25
    step = round((1 if fine else 2) / h)
    s = (0.74 if f["R"] < 2.8 else 0.93) if fine else 1.27
    peak = np.linalg.norm(J, axis=(0, 1)).max()
    info = dict(pitch_a=h * step, kernel_a=s, peak=float(peak))
    if peak < 0.05:
        return [], dict(info, status="weak_jump")
    model = models(J, h, step, s)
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
    if score >= -2.5:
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
                "status": "site_reconstructed",
                "family": "basal_partial" if kind == "1/3<10-10>" else kind,
                "points": points.tolist(),
                "burgers_type": kind,
                "burgers_vector": signed.tolist(),
                "span_A": float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
                "burgers_convention": "signed displacement per forward tangent in stored point order",
            }
        )
    return branches, dict(info, status="reconstructed")


def _support(info, lines, a):
    if info.get("model") == "translation_patch":
        return info["relative_shift_gain"], info["radius_agreement"]
    return (
        -info["score"] * a / sum(l["span_A"] for l in lines),
        info["alignment"] / max(info["model_norm2"], 1.0e-10),
    )


def facet_shift(x, lines, f):
    """Displace sites by the signed areas subtended by the candidate slip facets.

    A fan from a shared point works also at balanced junctions. Changing that
    point changes the branch by a lattice step. Only the folded test is
    invariant to this choice. This kinematic check neglects core relaxation.
    """
    return refinement.responses(x, lines, f) @ refinement.vectors(lines, f)


def cut_atoms(f, lines):
    """Signed variant of the oriented-area budget in hcp_rim._cut_volume."""
    count = 0.0
    for line in lines:
        points = (np.asarray(line["points"]) - f["center"]) / f["a"]
        area = np.cross(points[:-1], points[1:]).sum(0) * 0.5
        count -= area @ np.asarray(line["burgers_vector"]) / f["a"]
    return float(count * 4 / np.prod(f["unit"]))


def observations(f):
    # Fixed sample in canonical spatial order. No random atom labels.
    ids = np.flatnonzero(np.linalg.norm(f["x"], axis=1) < f["R"] + 3.0)
    if len(ids) > 2400:
        order = np.lexsort(tuple(f["x"][ids].T))
        ids = ids[
            order[np.random.default_rng(812).choice(len(ids), 2400, replace=False)]
        ]
    return ids


def support(f, lines, ids):
    pred = facet_shift(f["x"][ids], lines, f)
    _, b, c = f["unit"]
    G = np.array([[2, 0, 0], [1, 3 / b, 0], [1, -3 / b, 0], [0, 0, 2 / c]])
    U = f["u"][ids]

    def loss(q):
        val = (1 - np.cos(2 * np.pi * (q @ G.T))).sum(0)
        return np.array([val[:3].sum() / 3, val[3]])

    off = loss(U)
    on = loss(U - pred)
    reverse = loss(U + pred)
    frac = (off - on) / np.maximum(off, 1.0e-6)
    restored = assign(f["x"][ids] - pred, f["origin"], f["unit"])[0]
    improvement = 1.0 - np.sum(restored**2) / max(np.sum(U**2), 1.0e-6)
    sigma = (off - on).sum() / max(off.sum(), 1.0e-6)
    # Volumetric consistency is meaningful for a single isolated population.
    atoms = cut_atoms(f, lines)
    net = int(f["excess"].sum())
    budget = abs(atoms - net) / max(20, abs(net), abs(atoms))
    # Test the sign near the line as well as over the entire window. A
    # distant elastic tail can have either sign after folding a full step.
    samples = np.vstack([np.asarray(l["points"]) for l in lines])
    near = cKDTree((samples - f["center"]) / f["a"]).query(f["x"][ids])[0] < 2.5
    ref = loss(U[near]).sum()
    margin = (loss((U + pred)[near]).sum() - loss((U - pred)[near]).sum()) / max(
        ref, 1.0e-6
    )
    return dict(
        near_margin=float(margin),
        sampled_sites=len(ids),
        basal_gain=float(frac[0]),
        axial_gain=float(frac[1]),
        folded_gain=float(sigma),
        inverted_gain=float((off - reverse).sum() / max(off.sum(), 1.0e-6)),
        full_site_gain=float(improvement),
        implied_atoms=atoms,
        relative_budget_error=float(budget),
    )


def plate_line(f, patch, cid):
    p, b, _ = patch
    points = p * f["a"] + f["center"]
    kind = (
        ("<0001>" if np.linalg.norm(b[:2]) < 0.1 else "1/3<11-23>")
        if abs(b[2]) > 0.1
        else "1/3<11-20>"
    )
    return dict(
        method=METHOD,
        closed=True,
        cluster_id=cid,
        status="site_reconstructed",
        family=kind,
        points=points.tolist(),
        burgers_type=kind,
        burgers_vector=(b * f["a"]).tolist(),
        span_A=float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
        burgers_convention="signed displacement per forward tangent in stored point order",
    )


def reconstruct(window, unit, cluster, lib=None):
    """Fit from positions, cell and crop metadata. Labels never enter the fit."""
    unit = np.asarray(unit, float)
    if (
        unit.shape != (3,)
        or not np.isfinite(unit).all()
        or min(unit) <= 0
        or not 1.0 <= unit[2] / unit[0] <= 2.5
        or abs(unit[1] / unit[0] - np.sqrt(3)) > 0.01
    ):
        raise ValueError("Expected orthogonal HCP cell (a, sqrt(3)a, c)")
    center = np.asarray(window["center_A"], float)
    R = window["radius_A"] / unit[0]
    if (
        center.shape != (3,)
        or not np.isfinite(center).all()
        or not np.isfinite(R)
        or R < 0
    ):
        raise ValueError("Invalid displacement window geometry")
    x = np.asarray(window["positions"], float)
    if x.size and (x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all()):
        raise ValueError("Invalid atom coordinates")
    if not x.size or len(x) < 64:
        return [], dict(status="too_few_atoms")
    if R > 45:
        return [], dict(status="window_too_large", radius_a=float(R))
    outer = np.linalg.norm(x - center, axis=1) / unit[0] - R
    if ((outer > 5) & (outer < 9)).sum() < 64:
        return [], dict(status="insufficient_shell")
    f = prepare(window, unit, lib)
    coherence = None
    if f["error"] > 0.25:
        # The far field of a large loop can still be appreciable. Measure
        # cancellation of offsets within eight fixed spatial sectors. A
        # rigidly shifted or co-moving group has ratio one, confusion of
        # nearest sites in a disordered shell drives it towards zero.
        distance = np.linalg.norm(f["x"], axis=1) - R
        selected = (distance > 5) & (distance < 9)
        u = f["u"][selected]
        sector = (f["x"][selected] >= 0) @ [1, 2, 4]
        sums = np.zeros((8, 3))
        np.add.at(sums, sector, u)
        coherence = float(
            np.linalg.norm(sums, axis=1).sum()
            / max(np.linalg.norm(u, axis=1).sum(), 1.0e-9)
        )
        if f["error"] > 0.35 or coherence < 0.6:
            return [], dict(
                status="disordered_shell",
                outer_residual_A=float(unit[0] * f["error"]),
                shell_coherence=coherence,
            )
    info = diagnostics(f)
    if coherence is not None:
        info["shell_coherence"] = coherence
    info.update(cluster_id=cluster, radius_a=float(R))
    ids = observations(f)
    if len(ids) < 12:
        return [], dict(info, status="empty_interior")
    patch = translation_patch(f, info)
    candidates = []
    if patch is not None:
        line = plate_line(f, patch, cluster)
        compact = [line]
        test = support(f, compact, ids)
        mid = info["midplane"]
        # Both the conventional Frank jump and the lifted readings are kept.
        # In the AB-exchanged region short-period shifts are blind to a whole step.
        exchanged = (
            line["burgers_type"] == "<0001>"
            and mid["residual_a"] < 0.115
            and mid["base_a"] > 0.47
            and test["relative_budget_error"] < 0.27
            and R > 3
        )
        quality = (
            0.48 * test["full_site_gain"]
            + 0.52 * test["folded_gain"]
            - 0.12 * test["relative_budget_error"]
        )
        info.update(plate_check=test)
        if exchanged or (quality > 0.06 and test["full_site_gain"] > 0.0):
            # Strong full-step signature. Use its own evidence for admission.
            confidence = (mid["base_a"] - mid["residual_a"]) / 0.3
            agreement = np.sqrt(
                min(abs(info["net_atoms"]), mid["estimated_atoms"])
                / max(abs(info["net_atoms"]), mid["estimated_atoms"])
            )
            candidates.append(
                (
                    quality,
                    compact,
                    dict(
                        status="reconstructed",
                        model="translation_patch",
                        score=-confidence * line["span_A"] / f["a"],
                        relative_shift_gain=confidence,
                        radius_agreement=agreement,
                        **test,
                    ),
                )
            )
            if exchanged or (R < 2.1 and quality > 0.13):
                return compact, dict(info, **candidates[-1][2])
    h = 0.5 if R < 18 else 1.0
    J = jump_faces(f, h)
    if max(np.abs(J[0]).max(), np.abs(J[1]).max()) < 0.018 and not candidates:
        return [], dict(info, status="weak_jump")
    attempts = []
    # Test a partial-translation registration and a full-cell registration.
    for weight in [0.12, 0.85]:
        Jmix = J[0] * (1 - weight) + J[1] * weight
        lines, diag = solve(f, Jmix, h, cluster)
        diag.update(model="jump_faces", full_weight=weight)
        attempts.append(diag)
        if not lines:
            continue
        gain, proj = _support(diag, lines, f["a"])
        if gain < MIN_GAIN or proj < MIN_PROJECTION:
            continue
        test = support(f, lines, ids)
        diag.update(test)
        if (
            test["folded_gain"] <= 0.015
            or test["near_margin"] <= 0
            and test["folded_gain"] <= test["inverted_gain"]
        ):
            continue
        if test["axial_gain"] < -0.04 or test["basal_gain"] < -0.04:
            continue
        quality = (
            0.25 * test["full_site_gain"]
            + 0.75 * test["folded_gain"]
            - 0.10 * test["relative_budget_error"]
            - 0.009 * len(lines)
        )
        candidates.append((quality, lines, diag))
        if (
            len(lines) == 1
            and test["folded_gain"] > 0.44
            and test["full_site_gain"] > 0.4
        ):
            break
    info["trials"] = attempts
    if not candidates:
        return [], dict(info, status="no_supported_model")
    quality, lines, diag = max(candidates, key=lambda item: item[0])
    if diag["model"] == "jump_faces" and len(lines) == 1:
        alternative = refine_basal(f, lines[0], ids)
        if alternative is not None:
            line, test, comparison = alternative
            info["vector_test"] = comparison
            lines = [line]
            diag = dict(diag, **test)
    if diag["model"] == "jump_faces":
        split = None
        if len(lines) == 1:
            split = resolve_pair(f, lines[0])
        elif len(lines) == 3:
            split = axial_alternative(f, lines, ids)
        if split is not None:
            pair, evidence = split
            test = support(f, pair, ids)
            # The seed remains an available hypothesis. Verify the proposed
            # pair on the whole crop before charging for its extra length.
            gain, _ = _support(diag, pair, f["a"])
            if (
                gain >= MIN_GAIN
                and test["folded_gain"] > 0.015
                and (
                    "shared_arc_gain" not in evidence
                    or (
                        test["relative_budget_error"] <= diag["relative_budget_error"]
                        and test["full_site_gain"] > diag["full_site_gain"]
                        and test["folded_gain"] > diag["folded_gain"]
                    )
                )
                and test["folded_gain"] > test["inverted_gain"]
                and min(test["basal_gain"], test["axial_gain"]) >= -0.04
            ):
                lines = pair
                info["pair_test"] = evidence
                diag = dict(diag, **test)
    if diag["model"] == "jump_faces" and "pair_test" not in info:
        lines, diag = remodel(f, lines, ids, diag)
        if len(lines) >= 3:
            lines, diag = resolve_short_split(f, lines, ids, diag)
        if coherence is not None and len(lines) > 1:
            lines, diag = check_detached_rings(f, lines, ids, diag)
    return lines, dict(info, **diag)


def check_detached_rings(f, lines, ids, diag):
    """Test a detached ring when coherent outer motion obscures occupancy.

    If even the sign of the window population disagrees, a joint fit can
    admit an extra loop on the strength of the other paths. Test removal
    against the local offsets and both whole-window residuals. Keep all
    junctions intact and make at most one change.
    """
    if diag["implied_atoms"] * f["excess"].sum() >= 0:
        return lines, diag
    choices = []
    for group in _components(lines):
        if len(group) != 1 or not group[0]["closed"]:
            continue
        ring = group[0]
        candidate = [line for line in lines if line is not ring]
        test = support(f, candidate, ids)
        if (
            test["folded_gain"] <= diag["folded_gain"]
            or test["full_site_gain"] <= diag["full_site_gain"]
            or test["relative_budget_error"] > diag["relative_budget_error"]
            or min(test["axial_gain"], test["basal_gain"]) < -0.04
            or test["near_margin"] <= 0
        ):
            continue
        p = (np.asarray(ring["points"]) - f["center"]) / f["a"]
        local = np.flatnonzero(cKDTree(p).query(f["x"])[0] < 2.5)
        part = refinement.groups(f, local)
        if min((part < 3).sum(), (part == 3).sum()) < 12:
            continue
        base = refinement.loss(f, local, facet_shift(f["x"][local], lines, f))
        loss = refinement.loss(f, local, facet_shift(f["x"][local], candidate, f))
        gains = refinement.gains(f, local, base, loss)
        if gains.min() >= 0.01:
            evidence = dict(
                removed=ring["burgers_type"], span_A=ring["span_A"],
                local_sites=len(local), local_gains=gains.tolist(),
            )
            choices.append((gains.min(), candidate, dict(diag, **test, detached=evidence)))
    if not choices:
        return lines, diag
    _, candidate, info = max(choices, key=lambda item: item[0])
    return candidate, info


def resolve_short_split(f, lines, ids, diag):
    """Compare a local split to the same whole rim along either measured arm.

    The short arms must run between the same two junctions. Replace both
    together only if the unsplit step predicts the offsets better locally
    and over the entire crop. Never bridge space without a measured path.
    """
    for group in _components(lines):
        if len(group) != 3 or any(line["closed"] for line in group):
            continue
        main, left, right = sorted(group, key=lambda line: -line["span_A"])
        if left["span_A"] > 4 * f["a"] or main["span_A"] < 4 * left["span_A"]:
            continue
        start, end = main["points"][0], main["points"][-1]

        def oriented(line):
            p = line["points"]
            if p[0] == end and p[-1] == start:
                return p, np.asarray(line["burgers_vector"])
            if p[0] == start and p[-1] == end:
                return p[::-1], -np.asarray(line["burgers_vector"])
            return None

        a, b = oriented(left), oriented(right)
        if (
            a is None
            or b is None
            or not np.allclose(a[1] + b[1], main["burgers_vector"], atol=1.0e-7, rtol=0)
        ):
            continue
        near = (
            cKDTree((np.asarray(a[0] + b[0]) - f["center"]) / f["a"]).query(
                f["x"][ids]
            )[0]
            < 2.5
        )
        local = ids[near]
        part = refinement.groups(f, local)
        if min((part < 3).sum(), (part == 3).sum()) < 12:
            continue
        base = refinement.loss(f, ids, facet_shift(f["x"][ids], lines, f))
        choices = []
        for arm, _ in (a, b):
            path = main["points"] + arm[1:]
            length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            ring = dict(main, points=path, closed=True, span_A=length)
            candidate = [
                ring if line is main else line
                for line in lines
                if line is not left and line is not right
            ]
            pred = facet_shift(f["x"][ids], candidate, f)
            loss = refinement.loss(f, ids, pred)
            gains = refinement.gains(f, local, base[near], loss[near])
            if gains.min() < 0.01 or refinement.gains(f, ids, base, loss).min() <= 0:
                continue
            test = support(f, candidate, ids)
            if (
                test["relative_budget_error"] > diag["relative_budget_error"]
                or test["folded_gain"] <= diag["folded_gain"]
                or test["full_site_gain"] <= diag["full_site_gain"]
                or min(test["axial_gain"], test["basal_gain"]) < -0.04
                or (
                    test["near_margin"] <= 0
                    and test["folded_gain"] <= test["inverted_gain"]
                )
            ):
                continue
            details = dict(
                short_types=[left["burgers_type"], right["burgers_type"]],
                retained_type=main["burgers_type"],
                local_sites=len(local),
                local_gains=gains.tolist(),
                split_A=sum(l["span_A"] for l in group),
                single_A=length,
                prior_implied_atoms=diag["implied_atoms"],
            )
            choices.append(
                (gains.min(), candidate, dict(diag, **test, short_split=details))
            )
        if choices:
            _, updated, info = max(choices, key=lambda item: item[0])
            return updated, info
    return lines, diag


def axial_alternative(f, lines, ids):
    """Test whether a shared c segment actually masks two resolved axial rims."""
    if sorted(l["burgers_type"] for l in lines) != sorted(["c/2", "c/2", "<0001>"]):
        return None
    if any(l["closed"] for l in lines):
        return None
    main = next(l for l in lines if l["burgers_type"] == "<0001>")
    ends = {tuple(main["points"][j]) for j in [0, -1]}
    if any({tuple(l["points"][j]) for j in [0, -1]} != ends for l in lines):
        return None
    p = (np.array(main["points"]) - f["center"]) / f["a"]
    center = (p.min(0) + p.max(0)) / 2.0
    q = p - center
    radii = np.linalg.norm(q[:, :2], axis=1)
    if (
        len(p) < 8
        or np.max(abs(q[:, 2])) > 0.35
        or radii.min() < 3.4
        or radii.max() > 1.5 * radii.min()
    ):
        return None
    theta = np.unwrap(np.arctan2(q[:, 1], q[:, 0]))
    sweep = theta[-1] - theta[0]
    if (
        abs(sweep) < 1.5 * np.pi
        or abs(sweep) > 2 * np.pi
        or np.min(np.diff(theta) * np.sign(sweep)) < -0.08
    ):
        return None
    # Use the long arc only to initialise the two-radius landing test.
    t = np.linspace(0, np.sign(sweep) * 2 * np.pi, 49)
    circle = center + np.median(radii) * np.c_[np.cos(t), np.sin(t), np.zeros_like(t)]
    circle[-1] = circle[0]
    proposal = resolve_pair(
        f, dict(main, closed=True, points=(f["center"] + circle * f["a"]).tolist())
    )
    if proposal is None:
        return None
    pair, evidence = proposal
    if evidence.get("radial_fit") is None:
        return None
    old = refinement.loss(f, ids, facet_shift(f["x"][ids], lines, f))
    new = refinement.loss(f, ids, facet_shift(f["x"][ids], pair, f))
    gains = refinement.gains(f, ids, old, new)
    if gains.min() < 0.002:
        return None
    return pair, dict(evidence, shared_arc_gain=gains.tolist())


def remodel(f, lines, ids, diag):
    """Veto edits that improve a displacement template at the cost of site occupancy."""
    net = int(f["excess"].sum())
    seed_ids = ids
    ids = refinement.sample(f)
    part = refinement.groups(f, ids)
    if (
        abs(net) < 6
        or len(lines) > 80
        or diag["implied_atoms"] * net <= 0
        or min(np.count_nonzero(part == k) for k in (3, 4)) < 20
    ):
        return lines, diag
    angles = refinement.responses(f["x"][ids], lines, f)
    evidence = {}
    for name, propose, threshold in (
        ("family", refinement.family, 0.04),
        ("geometry", refinement.geometry, 0.002),
    ):
        candidate = propose(f, lines, ids, angles)
        if candidate is None:
            continue
        trial, details = candidate
        budget = abs(diag["implied_atoms"] - net)
        atoms = cut_atoms(f, trial)
        # A larger vector on an already oversized ring may fail the budget
        # even when strongly favoured by the offsets. Compare one joint edit.
        joint = False
        if (
            name == "family"
            and len(trial) == 1
            and trial[0]["closed"]
            and atoms / net > 1
        ):
            compact = refinement.inward(f, trial[0], atoms / net)
            if compact is not None:
                trial = [compact]
                atoms = cut_atoms(f, trial)
                details["inward_a"] = 0.25
                joint = True
        if (
            atoms * net <= 0
            or abs(atoms - net) >= budget
            or _support(diag, trial, f["a"])[0] < MIN_GAIN
        ):
            continue
        if name == "family" and not joint:
            trial_angles = angles
        else:
            trial_angles = refinement.responses(f["x"][ids], trial, f)
        pred = trial_angles @ refinement.vectors(trial, f)
        base = refinement.loss(f, ids, angles @ refinement.vectors(lines, f))
        gains = refinement.gains(f, ids, base, refinement.loss(f, ids, pred))
        if gains.min() < threshold:
            continue
        # Preserve comparability with the original whole-window seed checks.
        test = support(f, trial, seed_ids)
        if (
            test["folded_gain"] <= 0.015
            or min(test["axial_gain"], test["basal_gain"]) < -0.04
            or (
                test["near_margin"] <= 0
                and test["folded_gain"] <= test["inverted_gain"]
            )
        ):
            continue
        if name == "family":
            check = refinement.local_step(f, lines, trial, details)
            if check is not None:
                diag = dict(diag, local_step=check)
                if check["veto"]:
                    continue
        evidence[name] = dict(
            details,
            gains=gains.tolist(),
            atoms_before=diag["implied_atoms"],
            atoms_after=atoms,
        )
        lines, angles, diag = trial, trial_angles, dict(diag, **test)
        if joint:
            break
    if evidence:
        diag = dict(diag, refinement=evidence)
    return lines, diag


MIN_GAIN = 0.36
MIN_PROJECTION = 0.64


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
        info = dict(
            row["info"], cluster_id=row["cluster"], unit_A=list(map(float, row["unit"]))
        )
        diagnostics.append(info)
        if not lines:
            continue
        a = row["unit"][0]
        box = np.asarray(row["box"], float)
        gain, projection = _support(info, lines, a)
        info["candidates"] = len(lines)
        if info.get("model") == "jump_faces":
            info.update(gain_per_a=gain, projection=projection)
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


def refine_basal(f, line, ids):
    """Check adjacent quantised slip vectors on one closed rim.

    The axial content and geometry are fixed. Compare each candidate to the
    observed site offsets. A single additional p step in the basal net must
    improve both ideal-site distance and folded phase, including the latter
    on each of two spatially interleaved sets of sites. No junction is cut.
    """
    # The scalar far-field shape alone can overestimate the magnitude of
    # an isolated p or c/2. Only compare mixed p vs a directions at fixed c.
    mixed = {"c/2+p", "c/2+a", "c+p", "1/3<11-23>"}
    if not line["closed"] or line["burgers_type"] not in mixed:
        return None
    a = f["a"]
    b = np.array(line["burgers_vector"]) / a
    unit = f["unit"]
    scale = np.array([1 / np.sqrt(3), 1 / np.sqrt(3), unit[2] / 2])
    ijk = np.rint((b / scale) @ np.linalg.inv(BASIS)).astype(int)
    # A fixed surface has the same scalar displacement function for every b.
    step = (facet_shift(f["x"][ids], [line], f) @ b) / (b @ b)
    group = f["keys"][ids].sum(axis=1) % 2
    if min(group.sum(), len(ids) - group.sum()) < 20:
        return None
    _, width, c = unit
    g = np.array([[2, 0, 0], [1, 3 / width, 0], [1, -3 / width, 0], [0, 0, 2 / c]])
    u = f["u"][ids]

    def loss(residual):
        costs = (1.0 - np.cos(2 * np.pi * (residual @ g.T))) @ np.array(
            [1 / 3, 1 / 3, 1 / 3, 1.0]
        )
        return np.bincount(group, weights=costs)

    baseline = loss(u - np.outer(step, b))
    null = loss(u)
    previous = support(f, [line], ids)
    best = None
    for i, j in ((1, 0), (0, 1), (1, 1), (-1, 0), (0, -1), (-1, -1)):
        index = ijk + [i, j, 0]
        family = _family(index)
        if family not in mixed:
            continue
        new = (index @ BASIS) * scale
        gain = (baseline - loss(u - np.outer(step, new))) / np.maximum(null, 1.0e-6)
        if min(gain) < 0.02 or gain.mean() < 0.04:
            continue
        candidate = dict(
            line,
            burgers_type=family,
            burgers_vector=(new * a).tolist(),
            family="basal_partial" if family == "1/3<10-10>" else family,
        )
        test = support(f, [candidate], ids)
        full = test["full_site_gain"] - previous["full_site_gain"]
        if (
            full < 0.04
            or test["relative_budget_error"] > previous["relative_budget_error"] + 0.1
            or test["near_margin"] <= 0
            or min(test["axial_gain"], test["basal_gain"]) < -0.04
        ):
            continue
        if best is None or test["folded_gain"] > best[1]["folded_gain"]:
            best = (
                candidate,
                test,
                dict(
                    seed_family=line["burgers_type"],
                    seed_vector_A=line["burgers_vector"],
                    folded_improvements=gain.tolist(),
                    full_site_improvement=full,
                ),
            )
    return best


def resolve_pair(f, line):
    """Compare a compact loop to two offset partials on the same occupied sites.

    Only nearly planar single rings with enough material on both sides can
    support this extra degree of freedom. Boundary points are moved radially
    in the measured shape, keeping the fitted centre and aggregate b.
    """
    if not line["closed"] or line["burgers_type"] not in ("<0001>", "1/3<11-20>"):
        return None
    a = f["a"]
    p = (np.asarray(line["points"]) - f["center"]) / a
    b = np.asarray(line["burgers_vector"])
    if len(p) < 8:
        return None
    center = np.mean(p[:-1], axis=0)
    q = p - center
    ev = np.linalg.eigvalsh(np.cov(q[:-1].T))
    r = np.linalg.norm(q, axis=1)
    if ev[0] > 0.09 * ev[1] or ev[1] < 0.3 * ev[2] or r.min() < 3.4:
        return None
    if line["burgers_type"] == "<0001>":
        choices = [[b * 0.5, b * 0.5]]
        family = "c/2"
    else:
        off = np.cross([0, 0, 1], b) / np.sqrt(12)
        choices = [[b * 0.5 + off, b * 0.5 - off], [b * 0.5 - off, b * 0.5 + off]]
        family = "1/3<10-10>"
    if family == "c/2" and np.std(q[:, 2]) < 0.35:
        # Compare a single c step to two c/2 steps. A broad band of sites
        # midway between successive basal layers is a direct split signature.
        return axial_pair(f, line, p, q, r, b)
    ids = np.flatnonzero(cKDTree(p).query(f["x"])[0] < 1.65)
    if len(ids) < 60:
        return None
    # Two complementary groups, fixed by ideal site. No holdout frame is
    # implied. This guards against a local improvement confined to one side.
    keys = f["keys"][ids]
    group = keys.sum(1) % 2
    if min(group.sum(), len(ids) - group.sum()) < 20:
        return None
    _, width, c = f["unit"]
    proj = np.array([[2, 0, 0], [1, 3 / width, 0], [1, -3 / width, 0], [0, 0, 2 / c]])

    def score(lines):
        diff = f["u"][ids] - facet_shift(f["x"][ids], lines, f)
        errors = (1 - np.cos(2 * np.pi * diff @ proj.T)) @ np.array(
            [1 / 3, 1 / 3, 1 / 3, 1.0]
        )
        return np.bincount(group, weights=errors)

    baseline = score([line])
    empty = score([])
    best = None
    for sep in [1.4, 2.1, 3.0, 4.0, 5.0, 6.0]:
        if r.min() < sep / 2 + 0.8:
            continue
        for pair in choices:
            proposal = []
            for side, vec in zip((1, -1), pair):
                y = (p + side * q / r[:, None] * sep * 0.5) * a + f["center"]
                length = float(np.linalg.norm(np.diff(y, axis=0), axis=1).sum())
                proposal.append(
                    dict(
                        line,
                        points=y.tolist(),
                        burgers_vector=vec.tolist(),
                        burgers_type=family,
                        family="basal_partial" if family == "1/3<10-10>" else family,
                        span_A=length,
                    )
                )
            gain = (baseline - score(proposal)) / np.maximum(empty, 1.0e-8)
            if (
                min(gain) > 0.04
                and gain.mean() > 0.075
                and (best is None or gain.mean() > best[0])
            ):
                best = (
                    float(gain.mean()),
                    proposal,
                    dict(
                        parent=line["burgers_type"],
                        separation_a=sep,
                        gains=gain.tolist(),
                    ),
                )
    if best is not None:
        return best[1], best[2]


def axial_pair(f, line, p, q, r, b):
    center = p[0] - q[0]
    _, _, c = f["unit"]
    h = c / 2
    x = f["x"] - center
    near = (np.abs(x[:, 2]) < 1.7 * h) & (
        np.linalg.norm(x[:, :2], axis=1) < r.max() + 3
    )
    if np.count_nonzero(near) < 60:
        return None
    # Interpolate the fitted radius in each atom's azimuth. Limit this
    # remodelling step to rings with only one radius in each direction.
    theta = np.unwrap(np.arctan2(q[:, 1], q[:, 0]))
    delta = np.diff(theta)
    if (
        abs(abs(theta[-1] - theta[0]) - 2 * np.pi) > 0.01
        or np.min(delta * np.sign(delta.sum())) < -0.08
    ):
        return None
    y = x[near]
    t = np.arctan2(y[:, 1], y[:, 0])
    d = np.linalg.norm(y[:, :2], axis=1) - np.interp(t, theta, r, period=2 * np.pi)
    group = f["keys"][near].sum(1) % 2
    if min(group.sum(), len(group) - group.sum()) < 20:
        return None
    land = np.cos((2 * np.pi / h) * f["u"][near, 2])

    def err(model):
        return np.bincount(group, weights=(land - model) ** 2)

    # A softened step at the closest layer, conventionally h/2 away.
    steps = {
        v: np.arctan2(v - d, h * 0.5) + np.pi * 0.5
        for v in np.arange(-5, 5.1, 0.25)
        if v + r.min() >= 1.1
    }
    zero = err(1.0)
    baseline = np.min([err(np.cos(2 * s)) for s in steps.values()], axis=0)
    best = None
    for outer in [v for v in steps if v >= 0]:
        for inner in [v for v in steps if v <= 0]:
            if not 1.5 <= outer - inner <= 6.0:
                continue
            gain = (baseline - err(np.cos(steps[outer] + steps[inner]))) / np.maximum(
                zero, 1.0e-6
            )
            if (
                min(gain) > 0.07
                and gain.mean() > 0.12
                and (best is None or gain.mean() > best[0])
            ):
                best = (gain.mean(), outer, inner, gain)
    if best is None:
        return None
    _, outer, inner, gain = best
    pair = []
    fit = refinement.axial_shape(
        theta, r, t, np.linalg.norm(y[:, :2], axis=1), land, group, h, [outer, inner]
    )
    for j, offset in enumerate([outer, inner]):
        shape = p + q / r[:, None] * offset if fit is None else center + fit[0][:, j]
        coords = shape * f["a"] + f["center"]
        length = float(np.linalg.norm(np.diff(coords, axis=0), axis=1).sum())
        pair.append(
            dict(
                line,
                points=coords.tolist(),
                burgers_vector=(b * 0.5).tolist(),
                burgers_type="c/2",
                family="c/2",
                span_A=length,
            )
        )
    return pair, dict(
        parent=line["burgers_type"],
        radial_fit=None if fit is None else fit[1],
        separation_a=float(outer - inner),
        gains=gain.tolist(),
        offsets_a=[float(outer), float(inner)],
    )


def analyze(cascade, native, partial, path=None):
    if (
        not isinstance(native, dict)
        or native.get("mode") != "direct_displacement"
        or native.get("status") != "evaluated"
    ):
        raise RuntimeError(
            "Missing direct HCP displacement windows. Check cell geometry and AnuVikar build."
        )
    if not partial:
        raise ValueError("HCP site reconstruction requires a partial report")
    if not path:
        raise RuntimeError("Missing native library for HCP site capture")
    lib = library(path)
    rows = []
    for region in native["regions"]["rims"]:
        cid = region["cluster_id"]
        window = region["displacement_window"]
        lines, info = reconstruct(window, native["unit"], cid, lib)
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
    cascade["hcp_partial_analysis"] = assemble(rows)


def _valid_branch(b, i, units):
    allowed = {
        "method",
        "closed",
        "cluster_id",
        "status",
        "family",
        "points",
        "burgers_type",
        "burgers_vector",
        "span_A",
        "burgers_convention",
        "line_id",
    }
    if not isinstance(b, dict) or set(b) != allowed:
        return False
    if (
        b["method"] != METHOD
        or b["line_id"] != i
        or b["status"] != "site_reconstructed"
        or b["burgers_type"] not in FAMILY.values()
        or b["family"]
        != ("basal_partial" if b["burgers_type"] == "1/3<10-10>" else b["burgers_type"])
    ):
        return False
    try:
        p = np.asarray(b["points"], float)
        v = np.asarray(b["burgers_vector"], float)
        a, _, c = units[b["cluster_id"]]
        basis = BASIS * np.array([a / np.sqrt(3), a / np.sqrt(3), c / 2])
        index = v @ np.linalg.inv(basis)
        return (
            a > 0
            and c > 0
            and np.allclose(index, np.rint(index), atol=1.0e-6, rtol=0)
            and _family(np.rint(index).astype(int)) == b["burgers_type"]
            and p.ndim == 2
            and p.shape[1] == 3
            and len(p) >= 2
            and v.shape == (3,)
            and np.isfinite(v).all()
            and np.linalg.norm(v) > 0
            and np.isfinite(p).all()
            and b["closed"] == np.array_equal(p[0], p[-1])
            and np.isfinite(b["span_A"])
            and b["span_A"] > 0
            and np.isclose(
                np.linalg.norm(np.diff(p, axis=0), axis=1).sum(),
                b["span_A"],
                rtol=1.0e-7,
            )
        )
    except (ValueError, TypeError, KeyError, np.linalg.LinAlgError):
        return False


def validate(cascade):
    """Reject mixed provenance instead of replaying stored paths or parent probes."""
    entries = [
        cascade[k]
        for k in ("hcp_partial_analysis", "hcp_partial_lines")
        if k in cascade
    ]
    if (
        cascade.get("hcp_direct") not in SITE_VERSIONS
        or "hcp_partial_lines" in cascade
        or len(entries) != 1
        or not isinstance(entries[0], dict)
        or not isinstance(entries[0].get("branches"), list)
        or entries[0].get("source") != METHOD
        or entries[0].get("version") != cascade["hcp_direct"]
        or entries[0].get("conservation") != "fit_constraint"
        or set(entries[0])
        - {"source", "version", "branches", "windows", "parameters", "conservation"}
        or not isinstance(entries[0].get("windows"), list)
        or cascade.get("hcp_basal_field")
        or cascade.get("hcp_field")
        or (cascade.get("hcp_parent_field") or {}).get("envelopes")
        or (cascade.get("hcp_parent_field") or {}).get("objects")
        or (cascade.get("hcp_parent_field") or {}).get("status", "not_measured")
        != "not_measured"
    ):
        raise ValueError(
            "HCP site reconstruction requires a site-only record. Reprocess from atoms or displacement windows."
        )
    units = {
        w["cluster_id"]: w["unit_A"]
        for w in entries[0]["windows"]
        if isinstance(w, dict) and "unit_A" in w and "cluster_id" in w
    }
    if any(
        not _valid_branch(b, i, units) for i, b in enumerate(entries[0]["branches"])
    ):
        raise ValueError("Invalid ideal-site branch, geometry or Burgers vector")
    return entries[0]


def networks(cascade):
    return render(validate(cascade), cascade["hcp_direct"], METHOD)
