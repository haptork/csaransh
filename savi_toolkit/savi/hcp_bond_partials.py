"""Trace HCP partials by conserved Burgers closure on a local tetrahedral mesh.

The edges of each triangular face are mapped onto reciprocal, registered
nearest-neighbour bonds. Adjacent tetrahedra share exactly the same edge
paths, so the signed face closures sum to zero on every complete cell.
"""

import os
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import Delaunay, QhullError, cKDTree

from .hcp_bond_correspondence import _close_packed_templates, _correspondence

_FAMILIES = {(0, 12): ('basal_partial', '1/3<10-10>'), (3, 0): ('c/2', 'c/2'), (3, 12): ('c/2+p', 'c/2+p')}
# HD-005 (proposal, opt-in with SAVI_HCP_PARTIAL_DRAW=network): the closure c+p, a whole c with a basal partial.
# It is the line a c+a loop keeps at its steep ends when the other p has left on the basal plane (c+a = c+p + p);
# the field scan reads the same line in stretches as its two partials, c/2+p and c/2.
_CP_FAMILY = {(6, 12): ('c+p', 'c+p')}
# Under the same switch the whole vectors c+a and c are traced too: the short undissociated stretch a c+a loop keeps
# where its c+p lines and its p lines meet, which the linked network otherwise has to infer between two junctions.
_WHOLE_FAMILIES = {(6, 36): ('c+a', '1/3<11-23>'), (6, 0): ('c', '<0001>')}
# Under the same switch (full set, HD-005): the closures the mesh holds as lines without the tracer having been told
# to follow them. On the 3 nm c+a thermal states 10 to 30 mesh cells in a row carry a, c/2+a or c/2+2p, and the
# junctions of the followed lines were left with exactly these arms missing. a is the whole basal vector (two p
# lines closer than one mesh cell, or an undissociated stretch); c/2+a and c/2+2p are a c/2+p line with a p line
# that close beside it; 2p likewise two p lines of one vector.
_PAIR_FAMILIES = {(0, 36): ('a', '1/3<11-20>'), (3, 36): ('c/2+a', 'c/2+a'), (3, 48): ('c/2+2p', 'c/2+2p'),
                  (0, 48): ('2p', '2p')}


def _families():
    """The closures traced as lines: (|c| in sixths, 6 * basal norm squared in sixths) -> (family, Burgers type)."""
    if os.environ.get('SAVI_HCP_PARTIAL_DRAW') == 'network':
        return {**_FAMILIES, **_CP_FAMILY, **_WHOLE_FAMILIES, **_PAIR_FAMILIES}
    return _FAMILIES
_FACE_VERTICES = [[0, 1, 2], [1, 2, 3], [0, 2, 3], [0, 1, 3]]
# The longest way round, in units of a, by which an edge of the mesh without a registered bond is replaced by a path
# on the registered lattice (round a core): 12. HD-005 (proposal, with the switch of the linked drawing): 20. On the
# 340 c and c+a control states the longer way round reads the cores the tracer stopped at: free ends 60 to 39,
# junctions that do not conserve 11 to 5, lines the network had to require between junctions 338 to 35 A, joins
# across gaps 1304 to 416 A; the 3 nm mixed c+a, which read no c content in its thermal states, reads closed
# networks of c, c+p and p in all ten. On the 12 states with ends at unread atoms 40 a gives the same as 20 a.
# SAVI_HCP_DETOUR_A sets another length under the switch (to measure the dependence).
DETOUR_A = 12.0
NETWORK_DETOUR_A = 20.0


def _detour():
    if os.environ.get('SAVI_HCP_PARTIAL_DRAW') == 'network':
        return float(os.environ.get('SAVI_HCP_DETOUR_A') or NETWORK_DETOUR_A)
    return DETOUR_A


def _registered_graph(positions, box, unit):
    data = _correspondence(positions, box, box / unit, templates=_close_packed_templates(unit))
    det = np.linalg.det(data['G'])
    good = (data['unique'] == 12) & (data['rms'] < 0.12) & (det > 0.3) & (det < 2)
    q = positions[good]
    index = np.full(len(good), -1, int)
    index[good] = np.arange(len(q))
    neighbors = data['neighbors'][good]
    start, slot = np.nonzero(good[neighbors])
    end = index[neighbors[start, slot]]
    values = data['reference_sixths'][good][start, slot]
    steps = {(int(i), int(j)): v for i, j, v in zip(start, end, values)}
    # Both registrations must assign the same undirected bond. Reject edges
    # across the seam of this Euclidean lift of the periodic atom window.
    edges = [
        (i, j)
        for i, j in steps
        if (j, i) in steps
        and np.array_equal(steps[i, j], -steps[j, i])
        and np.all(np.abs(q[j] - q[i]) < box / 2)
    ]
    steps = {edge: steps[edge].astype(int) for edge in edges}
    if edges:
        i, j = np.asarray(edges).T
        graph = csr_matrix((np.linalg.norm(q[i] - q[j], axis=1), (i, j)), shape=(len(q), len(q)))
    else:
        graph = csr_matrix((len(q), len(q)))
    return q, np.flatnonzero(good), graph, steps


def _face_closures(q, graph, steps, cells, a):
    faces = np.unique(np.sort(cells[:, _FACE_VERTICES], axis=-1).reshape(-1, 3), axis=0)
    edges = np.unique(faces[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2), axis=0)
    missing = defaultdict(list)
    for i, j in edges.tolist():
        if (i, j) not in steps:
            missing[i].append(j)
    paths = {}
    for i, ends in missing.items():
        # A bounded detour can cross a disordered core by going around it on
        # the registered lattice. Inaccessible edges leave the cell open.
        distances, predecessor = dijkstra(graph, indices=i, return_predecessors=True, limit=_detour() * a)
        for j in ends:
            if not np.isfinite(distances[j]):
                continue
            path = [j]
            while path[-1] != i:
                path.append(int(predecessor[path[-1]]))
            path.reverse()
            paths[i, j] = path
            steps[i, j] = np.sum([steps[e] for e in zip(path, path[1:])], axis=0)
    flux = {}
    for i, j, k in faces.tolist():
        if (i, j) in steps and (j, k) in steps and (i, k) in steps:
            vector = steps[i, j] + steps[j, k] - steps[i, k]
            if vector.any():
                flux[i, j, k] = vector
    return flux, paths


def _paths(cells, q, steps, flux):
    families = _families()
    positions = {}
    outgoing, incoming = defaultdict(list), defaultdict(list)
    for cell in cells:
        node = tuple(sorted(cell.tolist()))
        if any(e not in steps for e in combinations(node, 2)):
            continue
        faces = [f for f in combinations(node, 3) if f in flux]
        if len(faces) < 2:
            continue
        for f in faces:
            positions[f] = q[list(f)].mean(0)
        positions[node] = np.mean([positions[f] for f in faces], axis=0)
        for f in faces:
            b = flux[f]
            if (abs(b[2]), b[0] ** 2 + 3 * b[1] ** 2) not in families:
                continue
            sign = int(np.sign(b[np.flatnonzero(b)[0]]))
            key = tuple(sign * b)
            p0, p1, p2 = q[list(f)]
            interior = q[next(i for i in node if i not in f)]
            inward = np.dot(np.cross(p1 - p0, p2 - p0), interior - p0)
            # Phase winding has the opposite sign to ideal bond closure.
            start, end = (node, f) if inward * sign > 0 else (f, node)
            outgoing[key, start].append(end)
            incoming[key, end].append(start)
    visited = set()

    def continuous(k):
        return len(outgoing.get(k, ())) == len(incoming.get(k, ())) == 1

    for key, start in sorted(outgoing, key=continuous):
        for end in outgoing[key, start]:
            if (key, start, end) in visited:
                continue
            nodes = [start]
            while (key, nodes[-1], end) not in visited:
                visited.add((key, nodes[-1], end))
                nodes.append(end)
                if not continuous((key, end)):
                    break
                end = outgoing[key, end][0]
            yield np.asarray(key), nodes, np.asarray([positions[n] for n in nodes])


def _end_causes(cells, steps, flux):
    """Why a path of `_paths` stops at a mesh node (HD-005): returns cause(node). A path stops at a face when the
    cell beyond it is not part of the chain: 'unread atoms' when that cell is open (an edge of it has no registered
    bond path: the atoms there have no twelve close-packed neighbours, the core of a line or a disordered patch),
    'mesh edge' when there is no cell beyond (the surface of the atom window). It stops in a cell when the closure
    does not go on as one line there: 'junction' (other followed closures leave the cell) or 'vector not followed'
    (a closure of the cell is none of the followed ones)."""
    families = _families()
    complete, meshed = set(), defaultdict(list)
    for cell in cells:
        node = tuple(sorted(cell.tolist()))
        if all(e in steps for e in combinations(node, 2)):
            complete.add(node)
        for f in combinations(node, 3):
            meshed[f].append(node)

    def cause(node):
        if len(node) == 3:
            if any(c not in complete for c in meshed[node]):
                return 'unread atoms'
            return 'mesh edge' if len(meshed[node]) < 2 else 'junction'
        vectors = [flux[f] for f in combinations(node, 3) if f in flux]
        if any((abs(b[2]), b[0] ** 2 + 3 * b[1] ** 2) not in families for b in vectors):
            return 'vector not followed'
        return 'junction'
    return cause


def _circuits(nodes, paths, flux, rows):
    witnesses = {}
    for f in nodes:
        if len(f) != 3:
            continue
        i, j, k = f
        route = (
            paths.get((i, j), [i, j])[:-1] + paths.get((j, k), [j, k])[:-1] + paths.get((i, k), [i, k])[:0:-1]
        )
        # Drop immediate backtracking before recording the atom circuit.
        walk = []
        for v in route:
            if len(walk) >= 2 and walk[-2] == v:
                walk.pop()
            else:
                walk.append(v)
        while len(walk) >= 3 and walk[0] == walk[-2]:
            walk = walk[1:-1]
        if len(set(walk)) != len(walk) or len(walk) < 3:
            continue
        atom_rows = rows[walk].tolist()
        witnesses.setdefault(
            tuple(sorted(atom_rows)), dict(atom_rows=atom_rows, closure_sixths=flux[f].tolist())
        )
    return list(witnesses.values())


# Read the same six reciprocal reflections on atom polygons and on circular
# probes. The last two reflections are redundant checks on the decoded vector.
_REFLECTIONS = np.array([[2, 0, 0], [1, 3, 0], [1, -3, 0], [0, 0, 2], [2, 0, -2], [-2, 0, -2]])


class _PhaseField:
    def __init__(self, xyz, unit, box):
        self.xyz = np.remainder(xyz, box)
        self.xyz[self.xyz >= box] = 0.0
        self.box = box
        self.a = unit[0]
        self.tree = cKDTree(self.xyz, boxsize=box)
        self.waves = np.exp(2j * np.pi * (self.xyz / unit @ _REFLECTIONS.T))

    def reads(self, points, vector):
        groups = self.tree.query_ball_point(points % self.box, 2.1 * self.a)
        counts = [len(g) for g in groups]
        if min(counts) == 0:
            return False
        owner = np.repeat(np.arange(len(points)), counts)
        ids = np.concatenate(groups)
        delta = self.xyz[ids] - points[owner]
        delta -= self.box * np.rint(delta / self.box)
        squared = (delta**2).sum(1) / self.a**2
        expected = _REFLECTIONS @ vector
        for width in (0.5, 0.7):
            w = np.exp(-squared / (2 * width**2)) * (squared <= (3 * width) ** 2)
            total = np.maximum(np.bincount(owner, weights=w), 1.0e-12)
            z = (
                np.array(
                    [
                        np.bincount(owner, weights=w * v.real) + 1j * np.bincount(owner, weights=w * v.imag)
                        for v in self.waves[ids].T
                    ]
                ).T
                / total[:, None]
            )
            steps = np.angle(np.roll(z, -1, axis=0) * z.conj())
            good = (
                (6 * np.rint(steps.sum(0) / (2 * np.pi)) == expected)
                & (abs(z).min(0) >= 0.15)
                & (abs(steps).max(0) <= 0.75 * np.pi)
            )
            if not (good[:4].all() and good[4:].any()):
                return False
        return True


def _phase_witness(field, witnesses, lookup, xyz, points, vector):
    for i, witness in enumerate(witnesses):
        vertices = xyz[[lookup[row] for row in witness['atom_rows']]]
        edges = np.roll(vertices, -1, axis=0) - vertices
        probes = vertices[:, None, :] + edges[:, None, :] * np.arange(8)[None, :, None] / 8
        if field.reads(probes.reshape(-1, 3), -np.asarray(witness['closure_sixths'])):
            return dict(method='same_atom_polygon', circuit_index=i)

    # A bond polygon can graze the disordered core. Use a plane transverse to
    # the measured trace and require agreement at two radii at the same site.
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]

    def at(s):
        return np.array([np.interp(s, arc, v) for v in points.T])

    angle = np.arange(64) * 2 * np.pi / 64
    for fraction in (0.1, 0.3, 0.5, 0.7, 0.9):
        s = fraction * arc[-1]
        tangent = at(s + field.a) - at(s - field.a)
        length = np.linalg.norm(tangent)
        if length < 1.0e-8:
            continue
        tangent /= length
        u = np.cross(tangent, np.eye(3)[np.argmin(abs(tangent))])
        u /= np.linalg.norm(u)
        circle = u * np.cos(angle[:, None]) + np.cross(tangent, u) * np.sin(angle[:, None])
        radii = []
        for radius in (1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75):
            if field.reads(at(s) + radius * field.a * circle, vector):
                radii.append(radius)
                if len(radii) == 2:
                    return dict(
                        method='transverse_circles',
                        centre_A=at(s).tolist(),
                        tangent=tangent.tolist(),
                        radii_a=radii,
                    )
    return None


def reconstruct(window, box, unit, cluster, traced=None):
    """The lines of one atom window: paths of one Burgers closure with at least two atom circuits and a phase
    witness. `traced` (a list, HD-005): paths with their circuits but without a phase witness are appended to it
    as `bond_circuit_traced`; they are not lines of the record. The phase check reads reciprocal reflections round
    the line, and round a line with c/2 the circuit crosses the fault that line bounds, where the (0002) phase
    jumps by half a turn, so the check fails there for most of these lines although the closure is exact."""
    xyz = np.asarray(window['positions'], float)
    if len(xyz) < 13:
        return []
    q, ids, graph, steps = _registered_graph(xyz, box, unit)
    if len(q) < 4 or not steps:
        return []
    try:
        cells = Delaunay(q).simplices
    except QhullError:
        return []
    radius = window['radius_A'] + 4 * unit[0]
    cells = cells[np.linalg.norm(q[cells].mean(1) - window['center_A'], axis=1) < radius]
    flux, paths = _face_closures(q, graph, steps, cells, unit[0])
    branches = []
    if not flux:
        return branches
    field = _PhaseField(xyz, unit, box)
    lookup = {row: i for i, row in enumerate(window['rows'])}
    rows = np.asarray(window['rows'])[ids]
    cause = _end_causes(cells, steps, flux) if traced is not None else None
    for vector, nodes, points in _paths(cells, q, steps, flux):
        if np.linalg.norm(np.ptp(points, axis=0)) < unit[0]:
            continue
        witnesses = _circuits(nodes, paths, flux, rows)
        if len(witnesses) < 2:
            continue
        points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1.0e-7]]
        phase = _phase_witness(field, witnesses, lookup, xyz, points, vector)
        if phase is None and traced is None:
            continue
        closed = nodes[0] == nodes[-1]
        delta = points[1] - points[0] if closed else points[-1] - points[0]
        axis = int(np.argmax(np.abs(delta)))
        signed = vector * int(np.sign(delta[axis]))
        family, label = _families()[abs(vector[2]), vector[0] ** 2 + 3 * vector[1] ** 2]
        length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        (branches if phase is not None else traced).append(
            dict(
                closed=closed,
                status='bond_circuit_measured' if phase is not None else 'bond_circuit_traced',
                family=family,
                burgers_type=label,
                burgers_vector=(signed * unit / 6).tolist(),
                scan_axis=axis,
                cluster_id=cluster,
                points=points.tolist(),
                span_A=length,
                method='reciprocal_bond_circuits',
                burgers_convention='displacement winding for positive scan axis at the line sense used',
                bond_circuits=witnesses,
                phase_witness=phase,
                # HD-005: why the path stops at its first and at its last point (None without the switch)
                **({'end_causes': ['ring', 'ring'] if closed else [cause(nodes[0]), cause(nodes[-1])]} if cause else {}),
            )
        )
    return branches
