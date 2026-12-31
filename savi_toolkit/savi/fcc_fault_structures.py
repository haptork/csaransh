"""Structures made of free fault sheets joined by resolved junction lines.

A stacking-fault tetrahedron grown from a vacancy layer has three sheared faces that meet at an
apex, joined pairwise by 1/6<110> stair-rods, and a fourth face that is the vacancy layer itself.
The three sheared faces predict a base plane. This measurement leaves the stacking and
formation history of that plane open.

``three_face``: three fault sheets on three different {111} planes, none of them a side of a
loop or a face of a closed tetrahedron, where each pair is joined by one resolved 1/6<110> line
and nothing else is attached, and all three open from their common point (the apex) into the
same corner. The record gives the apex, the fourth <111> as axis, how far each face reaches
along the axis, the triangle that the three faces predict for the fourth face, and the
surviving vacancies and interstitials inside.

By itself it is not a closed tetrahedron: the fourth face is predicted from the other three.
``closure`` tells whether the fourth face is measured (``_closure``): when the three measured
face partials are the three Shockley partials of one Frank vector b_F along the axis (each leaves
a 1/6<110> stair-rod, b_F - v), and the vacancy layer that the three faces were sheared out of
lies just past their reach (the most crowded layer of surviving vacancies inside, or an accepted
free fault patch on the fourth {111}), the object is a closed stacking-fault tetrahedron: its
three base edges are stair-rods b_F - v as well, and its faces carry no Shockley line.
"""
from itertools import product

import numpy as np

from .shockley_faults import LATTICE_SLACK, _mi, _unwrap_sheet

PLANES = [np.array(v) for v in ((1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1))]
CLAIMED = ('junction', 'inferred', 'provisional')
# Vacancies are counted from the apex to this many {111} layers past the reach of the faces: the
# vacancy layer lies just past the last sheared layer, and the reach of a face is known to a layer.
BASE_SLACK_LAYERS = 2.0
# A layer of surviving vacancies is a measured base when it holds at least this many: the least
# vacancy sheet read anywhere (two faulted sites on each side of a site, rim_fault._rim_split_frank).
BASE_MIN_VACANCIES = 6
# A closed tetrahedron with n atoms along an edge holds n (n + 1) / 2 vacancies. The closure records
# the surviving vacancies inside it (apex to base layer) against that number ('vacancy_ratio'); it is a
# reading only, not a test: on the benchmark it is 0.82-1.35, and in cascades the count can take in
# vacancies of neighbouring defects or miss clipped ones (reviewer, 3 Dec).


def _family(v):
    return '<' + ''.join(str(x) for x in sorted(np.abs(np.asarray(v, int)).tolist())) + '>'


def _congruent(plane, v):
    """The Shockley partials (a/6) on ``plane`` that equal ``v`` up to a lattice vector: a fault
    sheet is measured as a jump modulo the lattice, so each of these describes the same fault."""
    from .shockley_faults import V112
    plane, v = np.asarray(plane, int), np.asarray(v, int)
    out = [np.asarray(w, int) for w in V112 if int(np.asarray(w) @ plane) == 0
           and all(x % 3 == 0 for x in np.abs(np.asarray(w, int) - v))]
    return sorted(out, key=lambda w: (not (w == v).all(), w.tolist()))


def _closure(record, nodes, variants, entries, apex, axis, edge_dirs, faces_inward, P, reach, alive, const, box, planes=None):
    """Is the fourth face of a three-face structure measured? See the module text.

    ``variants``: the measured Shockley partial (a/6) of each face, in the order of ``nodes``;
    ``edge_dirs``: unit edge directions from the apex for the face pairs (0,1), (0,2), (1,2);
    ``alive``: surviving defect rows (x, y, z, type, ., surviving)."""
    nn, d111 = const['nn'], const['d111']
    slack = 0.5
    axis_int = np.rint(axis * np.sqrt(3.0)).astype(int)
    out = dict(state='open', frank_a6=None, base=None, reason=None)
    if any(v is None for v in variants):
        out['reason'] = 'face_partials_not_one_frank_vector'
        return out
    # each face may be read in any of its lattice-equivalent forms (``_congruent``)
    forms = [_congruent(pl, v) if pl is not None else [np.asarray(v, int)]
             for pl, v in zip(planes or [None] * len(variants), variants)]
    signs = [sg for sg in (1, -1)
             if all(any(_family(2 * sg * axis_int - w) == '<011>' for w in f) for f in forms)]
    if len(signs) != 1:
        out['reason'] = 'face_partials_not_one_frank_vector'
        return out
    b_frank = 2 * signs[0] * axis_int
    variants = [next(w for w in f if _family(b_frank - w) == '<011>') for f in forms]
    out['face_partials_a6'] = [np.asarray(v, int).tolist() for v in variants]
    out['frank_a6'] = b_frank.tolist()
    top = max(reach)

    def between_faces(X):
        keep = np.ones(len(X), bool)
        for n, inward in faces_inward:
            keep &= ((X - apex) @ n) * np.sign(inward @ n) >= -0.5 * d111 - LATTICE_SLACK * nn
        return keep
    base = None
    window = lambda x: top < x <= top + BASE_SLACK_LAYERS + slack

    # the vacancy layer: the most crowded layer of surviving vacancies between the faces, among the
    # layers just past their reach (read locally: a denser layer further out belongs to something
    # else and is only noted)
    V = np.asarray([c[:3] for c in alive if c[3] == 0], float).reshape(-1, 3)
    h = np.zeros(0)
    if len(V):
        V = apex + _mi(V - apex, box)
        V = V[between_faces(V)]
        h = np.round(2.0 * (V - apex) @ axis / d111) / 2.0
        layers, counts = np.unique(h, return_counts=True) if len(h) else (np.array([]), np.array([], int))
        local = [(float(l), int(c)) for l, c in zip(layers, counts) if window(l)]
        if local:
            l_best, c_best = max(local, key=lambda t: (t[1], -t[0]))
            if c_best >= BASE_MIN_VACANCIES:
                base = dict(source='vacancy_layer', height_layers=l_best, vacancies=c_best,
                            vacancies_between_faces=int(len(V)), patches=[],
                            site_positions=V[np.abs(h - l_best) < 1e-6].tolist(),
                            denser_layers_outside=[dict(height_layers=float(l), vacancies=int(c))
                                                   for l, c in zip(layers, counts) if not window(l) and c > c_best])
    # accepted free fault patches on the fourth {111}; the bonds of a patch on the vacancy layer sit
    # half a layer past it (the faulted layer pair next to it)
    patches = []
    for key, idx, sd, _ in entries:
        if key[0] != 'patch' or (key, idx) in nodes or sd.get('_P') is None or not len(sd['_P']):
            continue
        if abs(int(np.asarray(sd['plane'], int) @ axis_int)) != 3:
            continue
        M = apex + _mi(np.asarray(sd['_P'], float) - apex, box)
        hm = float(np.median((M - apex) @ axis / d111))
        if window(hm) and between_faces(M).mean() >= 0.5:
            patches.append((int(key[1]), float(np.round(2.0 * (hm - 0.5)) / 2.0), len(M)))
    if base is None and patches:
        # the layer nearest past the faces (the vacancy layer lies just past the last sheared one);
        # patches on other layers are not this base and are only noted
        layer = min(patches, key=lambda t: (t[1], -t[2]))[1]
        base = dict(source='fault_patch', height_layers=layer, vacancies=None, vacancies_between_faces=None, patches=[])
    if base is None:
        out['reason'] = 'no_measured_base'
        return out
    # the surviving vacancies inside the tetrahedron: between the faces, from the apex to the base layer
    base['vacancies_in_tetrahedron'] = int(np.sum(h <= base['height_layers'] + 0.5))
    base['patches'] = [k for k, l, _ in patches if abs(l - base['height_layers']) <= 0.5]
    base['other_patch_layers'] = [dict(patch=k, height_layers=l) for k, l, _ in patches
                                  if abs(l - base['height_layers']) > 0.5]
    out.update(state='closed', base=base)
    H = base['height_layers'] * d111
    corners = [apex + H / (e @ axis) * e for e in edge_dirs]
    # base edge of face k, between the corners of its two apex edges: (0,1)+(0,2), (0,1)+(1,2), (0,2)+(1,2)
    edges = []
    for k, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
        v = np.asarray(variants[k], int)
        edges.append(dict(kind='base', face=k, burgers_a6=(b_frank - v).tolist(),
                          points=[corners[i].tolist(), corners[j].tolist()]))
    for q, (i, k) in enumerate(((0, 1), (0, 2), (1, 2))):
        edges.append(dict(kind='upper', faces=[i, k], line=(record.get('lines') or [None] * 3)[q],
                          burgers_a6=(np.asarray(variants[i], int) - np.asarray(variants[k], int)).tolist(),
                          points=[apex.tolist(), corners[q].tolist()]))
    for e in edges:
        e['type'] = '1/6' + _family(e['burgers_a6']) if _family(e['burgers_a6']) != '<011>' else '1/6<110>'
        e['length'] = float(np.linalg.norm(np.subtract(*e['points'])))
    out.update(vertices=[apex.tolist()] + [c.tolist() for c in corners], edges=edges,
               edge_length=float(np.mean([e['length'] for e in edges if e['kind'] == 'base'])))
    ne = out['edge_length'] / nn
    out['vacancies_by_construction'] = float(ne * (ne + 1.0) / 2.0)
    out['vacancy_ratio'] = float(base['vacancies_in_tetrahedron'] / out['vacancies_by_construction'])
    return out


def on_faces(points, vertices, const, box):
    """Mask of the bond midpoints inside a tetrahedron or on its faces."""
    from .rim_fault import _inside_tetrahedron
    V = np.asarray(vertices, float)
    m = V.mean(0)
    return _inside_tetrahedron(m + _mi(np.asarray(points, float) - m, box), V, 0.5 * const['d111'])


def is_covered(vertices, entries, const, box):
    """Whether at least three faces of a tetrahedron are closed by the fault patches on them.

    A face is closed as in ``rim_fault._tetrahedron``: it holds TETRA_FILL of the fault of a full face, with
    the core of the lines along its edges left out of the area. Three bonds make a faulted site."""
    from .rim_fault import TETRA_FILL
    V = np.asarray(vertices, float)
    centre = V.mean(0)
    sheets = [(np.asarray(sd['plane'], float) / np.sqrt(3.0), centre + _mi(np.asarray(sd['_P'], float) - centre, box))
              for key, _, sd, _ in entries if key[0] == 'patch' and sd.get('_P') is not None and len(sd['_P'])]
    covers = []
    for apex in range(4):
        T = np.delete(V, apex, axis=0)
        n = np.cross(T[1] - T[0], T[2] - T[0])
        n /= np.linalg.norm(n)
        edge = float(np.linalg.norm(T[1] - T[0]))
        inset = max(edge - 2.0 * np.sqrt(3.0) * const['row'], 0.0)
        count = 0
        for normal, Q in sheets:
            if abs(abs(float(normal @ n)) - 1.0) > 1e-3:
                continue
            keep = np.abs((Q - T[0]) @ n) < (1.0 + LATTICE_SLACK) * const['d111']
            for i, j in ((0, 1), (1, 2), (2, 0)):
                side = np.cross(n, T[j] - T[i])
                side *= np.sign((T.mean(0) - T[i]) @ side) / np.linalg.norm(side)
                keep &= (Q - T[i]) @ side > -0.2 * const['a']
            count += int(keep.sum())
        covers.append(count * const['site_area'] / 3.0 >= TETRA_FILL * np.sqrt(3.0) / 4.0 * inset ** 2 and count > 0)
    return sum(covers) >= 3


def same_object(vertices, others, box):
    """Whether a tetrahedron shares its place with one of ``others``: centres within half an edge."""
    V = np.asarray(vertices, float)
    for W in others:
        W = np.asarray(W, float)
        edge = max(np.linalg.norm(V[1] - V[2]), np.linalg.norm(W[1] - W[2]))
        if np.linalg.norm(_mi(V.mean(0) - W.mean(0), box)) < 0.5 * edge:
            return True
    return False


def _unsigned(plane):
    plane = np.asarray(plane, int)
    return tuple(int(x) for x in plane * np.sign(plane[np.flatnonzero(plane)[0]]))


def three_face_structures(junctions, entries, const, box, coords=None):
    """Three-face structures among the junction records (see the module text).

    ``entries`` are the strips the junction rule saw, ``(key, index, strip, b)`` with the bond
    midpoints of each strip in ``strip['_P']``; ``junctions`` the records with their final states.
    Returns a list of records; each also gets the indices of its three lines in ``junctions``."""
    box = np.asarray(box, float)
    nn, d111 = const['nn'], const['d111']
    points = {(key, idx): sd['_P'] for key, idx, sd, _ in entries if sd.get('_P') is not None and len(sd['_P'])}
    free = lambda node: node[0][0] in ('patch', 'strip')
    # sheets joined by any record that claims something between them
    links, records = {}, {}
    for q, j in enumerate(junctions):
        if j.get('kind', 'meeting') != 'meeting' or j.get('state') not in CLAIMED or len(j.get('sides') or []) != 2:
            continue
        a, b = [((s['loop'], s['side']) if free((s['loop'],)) else (s['loop'], s['side'], _unsigned(s['plane'])))
                for s in j['sides']]
        links.setdefault(a, set()).add(b)
        links.setdefault(b, set()).add(a)
        records.setdefault(frozenset((a, b)), []).append(q)
    seen, out = set(), []
    for start in sorted(links, key=str):
        if start in seen:
            continue
        group, stack = set(), [start]
        while stack:
            node = stack.pop()
            if node not in group:
                group.add(node)
                stack.extend(links[node] - group)
        seen |= group
        nodes = sorted(group, key=str)
        if len(nodes) != 3 or not all(len(n) == 2 and free(n) and n in points for n in nodes):
            continue
        pairs = [frozenset((nodes[i], nodes[k])) for i, k in ((0, 1), (0, 2), (1, 2))]
        lines = [records.get(p, []) for p in pairs]
        if any(len(qs) != 1 for qs in lines):
            continue
        lines = [qs[0] for qs in lines]
        if any(junctions[q]['type'] != '1/6<110>' or junctions[q]['state'] != 'junction' for q in lines):
            continue
        planes = [next(np.asarray(s['plane'], int) for s in junctions[q]['sides'] if (s['loop'], s['side']) == n)
                  for n, q in zip(nodes, (lines[0], lines[0], lines[1]))]
        if len({_unsigned(p) for p in planes}) != 3:
            continue
        record = _three_planes('three_face', [[n] for n in nodes], planes, [points[n] for n in nodes],
                               [next((sd.get('_J6') for key, idx, sd, _ in entries if (key, idx) == n), None) for n in nodes],
                               lines, entries, coords, const, box)
        if record is None:
            continue
        out.append(record)
    return out


def _three_planes(kind, faces, planes, points, variants, lines, entries, coords, const, box):
    """A structure of three fault faces on three different {111} planes that open from one apex
    (see the module text): ``faces`` are the sheet keys of each face, ``points`` its bond
    midpoints, ``variants`` its measured partial, ``lines`` its measured apex lines (or None).
    Returns the record with its ``closure``, or None when the three do not open into one corner."""
    nn, d111 = const['nn'], const['d111']
    nodes = [n for face in faces for n in face]
    # geometry from one source: the three fault planes, each through its own bond midpoints
    ref = _unwrap_sheet(points[0], box).mean(0)
    P = [ref + _mi(np.asarray(Q, float) - ref, box) for Q in points]
    normals = [p / np.sqrt(3.0) for p in planes]
    apex = np.linalg.solve(np.array(normals), [float(np.mean(Q @ n)) for Q, n in zip(P, normals)])
    centre = np.mean([Q.mean(0) for Q in P], axis=0)
    axis = next(n for n in PLANES if _unsigned(n) not in {_unsigned(p) for p in planes}) / np.sqrt(3.0)
    if (centre - apex) @ axis < 0:
        axis = -axis
    edge = {}
    for i, k in ((0, 1), (0, 2), (1, 2)):
        e = np.cross(normals[i], normals[k])
        e /= np.linalg.norm(e)
        edge[(i, k)] = edge[(k, i)] = e if e @ axis > 0 else -e
    # every face must lie between its own two edges: then the three open into one corner,
    # which is also where each pair of faces meets at 70.5 degrees
    opening = True
    for i in range(3):
        others = [k for k in range(3) if k != i]
        basis = np.array([edge[(i, others[0])], edge[(i, others[1])]]).T
        coefficients = np.linalg.lstsq(basis, P[i].mean(0) - apex, rcond=None)[0]
        opening &= bool((coefficients > 0).all())
    if not opening:
        return None
    reach = [float(((Q - apex) @ axis).max() / d111) for Q in P]
    height = float(np.median(reach))
    corners = [apex + height * d111 / (e @ axis) * e for e in (edge[(0, 1)], edge[(0, 2)], edge[(1, 2)])]

    def inside(rows):
        """Surviving defects between the three faces (half a layer of slack), from the apex to
        BASE_SLACK_LAYERS past the reach of the faces."""
        if not len(rows):
            return 0
        v = _mi(np.asarray(rows, float) - apex, box)
        h = v @ axis / d111
        # lattice sites lie at whole and half layers from the apex and the faces, so these
        # bounds sit on site positions: the closed ones are met with the lattice slack
        slack = LATTICE_SLACK * nn
        keep = (h > slack / d111) & (h <= height + BASE_SLACK_LAYERS + slack / d111)
        for i, n in enumerate(normals):
            inward = np.mean([P[k].mean(0) for k in range(3) if k != i], axis=0) - apex
            keep &= (v @ n) * np.sign(inward @ n) >= -0.5 * d111 - slack
        return int(keep.sum())
    record = dict(kind=kind, sheets=[n[0] for n in nodes], faces=[[n[0] for n in face] for face in faces], planes=[p.tolist() for p in planes], lines=lines,
                  apex=apex.tolist(), axis=[int(x) for x in np.rint(axis * np.sqrt(3.0))],
                  face_reach_layers=reach, height_layers=height,
                  predicted_base=dict(corners=[c.tolist() for c in corners],
                                      edge_nn=float(np.linalg.norm(corners[0] - corners[1]) / nn)),
                  fault_bonds=int(sum(len(Q) for Q in P)))
    alive = [c for c in coords if len(c) > 5 and c[5] == 1] if coords is not None else []
    if coords is not None:
        record['vacancies'] = inside([c[:3] for c in alive if c[3] == 0])
        record['interstitials'] = inside([c[:3] for c in alive if c[3] == 1])
    faces_inward = [(n, np.mean([P[k].mean(0) for k in range(3) if k != i], axis=0) - apex)
                    for i, n in enumerate(normals)]
    record['closure'] = _closure(record, nodes, variants, entries, apex, axis,
                                 [edge[(0, 1)], edge[(0, 2)], edge[(1, 2)]], faces_inward, P, reach, alive, const, box, planes)
    return record


# Patches of one object touch: bond midpoints of two faces of a tetrahedron come within this many
# nn of each other along their common edge (two bond rows, one on each face).
GROUP_LINK = 2.0


def _open_faces(usable, used):
    """Choices of three unused sheets on three {111} families, with the fourth family as the base."""
    for base in PLANES:
        three = [[s for s in sheets if not used.intersection(s)] for f, sheets in usable.items() if f != _unsigned(base)]
        if len(three) == 3:
            yield from product(*three)


def plane_face_structures(entries, taken, coords, const, box):
    """Closed tetrahedra whose faces were read in pieces.

    At temperature the fault on one face of a small tetrahedron is often read as two or three
    accepted patches on one layer, whose jumps differ by a lattice vector (``_congruent``), and
    the stair-rods between the pieces are too short to resolve, so ``three_face_structures``
    has nothing to join. Here the free patches (not in ``taken``) are grouped by contact
    (GROUP_LINK); in a group, the patches of one {111} family that lie on one layer are one face.
    A neighbouring fault can touch the group, so each layer of a family is tried as that face. With
    each family in turn as the base, the other three faces are read as a three-face structure
    (``_three_planes``); a record is kept only when its fourth face is measured (state 'closed'), each
    open face lies on it by half or more of its bonds and the patches fill its faces (``is_covered``). The
    one with most bonds is taken, and the patches left are searched again. Kind 'plane_faces';
    ``lines`` are None (no apex line was resolved)."""
    box = np.asarray(box, float)
    nn, d111 = const['nn'], const['d111']
    patches = [(key, idx, sd) for key, idx, sd, _ in entries if key[0] == 'patch' and (key, idx) not in taken
               and sd.get('_P') is not None and len(sd['_P']) and sd.get('_J6') is not None]
    if len(patches) < 3:
        return []
    ref = np.asarray(patches[0][2]['_P'], float)[0]
    P = [ref + _mi(np.asarray(sd['_P'], float) - ref, box) for _, _, sd in patches]
    parent = list(range(len(patches)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(patches)):
        for k in range(i + 1, len(patches)):
            d = np.linalg.norm(_mi(P[i][:, None, :] - P[k][None, :, :], box), axis=2).min()
            if d <= GROUP_LINK * nn:
                parent[find(i)] = find(k)
    groups = {}
    for i in range(len(patches)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for members in groups.values():
        faces = {}
        for i in members:
            faces.setdefault(_unsigned(patches[i][2]['plane']), []).append(i)
        usable = {}
        for fam, idx in faces.items():
            n = np.asarray(fam, float) / np.sqrt(3.0)
            layer = [float(np.median(P[i] @ n) / d111) for i in idx]
            sheets = []
            for i, at in sorted(zip(idx, layer), key=lambda t: t[1]):
                if sheets and at - sheets[-1][0][1] <= 1.0:
                    sheets[-1].append((i, at))
                else:
                    sheets.append([(i, at)])
            for sheet in sheets:
                members_ = [i for i, _ in sheet]
                forms = _congruent(patches[members_[0]][2]['plane'], patches[members_[0]][2]['_J6'])
                if all(any((w == np.asarray(patches[i][2]['_J6'], int)).all() for w in forms) for i in members_):
                    usable.setdefault(fam, []).append(sorted(members_))
        used, best = set(), True
        while best is not None:
            best = None
            for faces_ in _open_faces(usable, used):
                nodes = [[(patches[i][0], patches[i][1]) for i in face] for face in faces_]
                lead = [max(face, key=lambda i: len(P[i])) for face in faces_]
                bonds = [np.vstack([P[i] for i in face]) for face in faces_]
                record = _three_planes('plane_faces', nodes, [np.asarray(patches[i][2]['plane'], int) for i in lead],
                                       bonds, [np.asarray(patches[i][2]['_J6'], int) for i in lead],
                                       None, entries, coords, const, box)
                if record is None or record['closure']['state'] != 'closed':
                    continue
                corners = record['closure']['vertices']
                if any(on_faces(Q, corners, const, box).mean() < 0.5 for Q in bonds) or \
                        not is_covered(corners, entries, const, box):
                    continue
                if best is None or record['fault_bonds'] > best['fault_bonds']:
                    best, spent = record, {i for face in faces_ for i in face}
            if best is not None:
                out.append(best)
                used |= spent
    return out
