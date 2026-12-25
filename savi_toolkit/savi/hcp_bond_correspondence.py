"""Reciprocal close-packed neighbour registration in the orthogonal HCP cell."""

import numpy as np
from scipy.spatial import cKDTree


def _close_packed_templates(unit):
    basal = np.array([[1, 0, 0], [-1, 0, 0], [0.5, 0.5, 0], [-0.5, -0.5, 0], [0.5, -0.5, 0], [-0.5, 0.5, 0]])
    triangle = np.array([[0.5, 1 / 6, 0], [-0.5, 1 / 6, 0], [0, -1 / 3, 0]])
    models = []
    # Same lateral triangles above/below: HCP A/B; opposite: FCC-like
    # stacking. This does not invoke or modify the FCC processing pipeline.
    for above_sign, below_sign in [(1, 1), (-1, -1), (1, -1), (-1, 1)]:
        above = triangle * above_sign
        above[:, 2] = 0.5
        below = triangle * below_sign
        below[:, 2] = -0.5
        models.append(np.vstack([basal, above, below]) * unit)
    return models


def _correspondence(p, lengths, cells, *, templates):
    # A tiny negative coordinate can round to exactly L after floating-point
    # remainder. cKDTree requires the half-open interval [0, L). Zero is the
    # equivalent periodic image; avoid an arbitrary epsilon or spatial shift.
    p = np.remainder(p, lengths)
    p = np.where(p >= lengths, 0.0, p)
    unit = lengths / cells
    neighbors = cKDTree(p, boxsize=lengths).query(p, k=13)[1][:, 1:]
    count = len(p)
    G = np.empty((count, 3, 3))
    rms = np.empty(count)
    unique = np.empty(count, dtype=np.int8)
    basis_type = np.empty(count, dtype=np.int8)
    reference = np.empty((count, 12, 3), dtype=np.int8)
    # Bound the temporary pairwise bond-distance arrays for large dumps.
    for start in range(0, count, 4096):
        stop = min(count, start + 4096)
        q = p[neighbors[start:stop]] - p[start:stop, None, :]
        q -= lengths * np.rint(q / lengths)
        inverse = np.linalg.pinv(q)
        candidates = []
        for template in templates:
            costs = np.linalg.norm(q[:, :, None, :] - template[None, None, :, :], axis=-1)
            assignment = costs.argmin(axis=-1)
            target = template[assignment]
            matrix = inverse @ target
            residual = np.sqrt(np.mean(np.sum((q @ matrix - target) ** 2, axis=-1), axis=-1)) / unit[0]
            distinct = np.sum(np.diff(np.sort(assignment, axis=-1), axis=-1) != 0, axis=-1) + 1
            admissible = distinct == 12
            determinant = np.linalg.det(matrix)
            admissible &= (determinant > 0.3) & (determinant < 2)
            score = np.where(admissible, residual, np.inf)
            candidates.append((matrix, residual, distinct, score, target))
        chosen = np.asarray([item[3] for item in candidates]).argmin(axis=0)
        basis_type[start:stop] = chosen
        index = np.arange(stop - start)
        G[start:stop] = np.asarray([item[0] for item in candidates])[chosen, index]
        rms[start:stop] = np.asarray([item[1] for item in candidates])[chosen, index]
        unique[start:stop] = np.asarray([item[2] for item in candidates])[chosen, index]
        target = np.asarray([item[4] for item in candidates])[chosen, index]
        reference[start:stop] = np.rint(6 * target / unit).astype(np.int8)
    return dict(
        positions=p,
        lengths=lengths,
        unit=unit,
        G=G,
        rms=rms,
        unique=unique,
        basis=basis_type,
        neighbors=neighbors,
        reference_sixths=reference,
    )
