"""Read the two terminating close-packed stacking translations on an inserted Frank rim."""
from itertools import product

import numpy as np

from .shockley_faults import LATTICE_SLACK

# A reversed triangle fixes a Shockley translation only modulo the FCC
# translation lattice. A sum of two representatives (components <= 4) has
# its nearest lattice points in this finite neighbourhood, in a/6 units.
_TRANSLATIONS = 3 * np.array([v for v in product(range(-2, 3), repeat=3) if sum(v) % 2 == 0])


def _residual(normals, rays):
    total = np.zeros(3, dtype=int)
    for normal, ray in zip(normals, rays):
        phase = normal.copy()
        phase[0] *= -2   # the three possible distinguished axes differ by FCC translations
        total -= ray * phase
    candidates = total - _TRANSLATIONS
    lengths = np.sum(candidates**2, axis=1)
    nearest = candidates[lengths == lengths.min()]
    if len(nearest) == 1:
        return nearest[0]


def _face(field, center, axis, normal, box, a):
    """Which half-plane terminates here? Count complete triangles from each layer face."""
    polarity = field[:, 3:6] @ normal
    selected = field[np.abs(polarity) == 3]
    signs = polarity[np.abs(polarity) == 3]
    delta = selected[:, :3] - center
    delta -= box * np.rint(delta / box)
    transverse = np.cross(axis, normal)
    radius = delta @ (transverse / np.linalg.norm(transverse)) / (a*np.sqrt(6)/4)
    height = delta @ normal / a  # units of d111
    # closed bounds are met with the lattice slack, open ones are missed by it (LATTICE_SLACK)
    slack = LATTICE_SLACK
    local = ((np.abs(delta @ axis) <= (1 + slack) * a/np.sqrt(2)) & (np.abs(radius) >= .5 - slack)
             & (np.abs(radius) <= 2.5 + slack))
    counts = []
    adjacent = []
    for ray in (-1, 1):
        side = local & (radius * ray > 0)
        counts.append([int(np.count_nonzero(side & (np.abs(height) < .5 - slack) & (signs*t > 0)))
                       for t in (-1, 1)])
        adjacent.append(any(all(np.any(side & (np.abs(height-layer) < .5 - slack) & (signs*t > 0))
                                for t in (-1, 1)) for layer in (-1, 1)))
    evidence = dict(normal=normal.tolist(), triangle_counts=counts, adjacent_reversal=adjacent)
    for i, ray in enumerate((-1, 1)):
        if all(counts[i]) and not any(counts[1-i]) and not adjacent[i]:
            return ray, evidence
    return None, evidence


def _sample(center, axis, normals, field, box, a):
    rec = dict(position=center.tolist(), type='undetermined', burgers_a6=None, faces=[])
    if field is None:
        return dict(rec, reason='registry_unavailable')
    rays = []
    for normal in normals:
        ray, evidence = _face(field, center, axis, normal, box, a)
        rays.append(ray)
        rec['faces'].append(evidence)
    if None in rays:
        return dict(rec, reason='missing_or_competing_registry')
    vector = _residual(normals, rays)
    family = { (0, 0, 2): '1/3<100>', (0, 1, 1): '1/6<110>' }
    kind = family.get(tuple(sorted(abs(vector)))) if vector is not None else None
    if kind is None:
        return dict(rec, reason='nonunique_or_unindexed_residual')
    return dict(rec, burgers_a6=vector.tolist(), type=kind)


def _station_count(length, a):
    """Stations along a line, one per two nearest-neighbour distances; a length that is a whole
    number of them gets that number (LATTICE_SLACK)."""
    return max(1, int(np.ceil(length / (np.sqrt(2)*a) - LATTICE_SLACK)))


def _require_line_extent(stations):
    # A single transverse section establishes two fault rays at a point.
    # A line assignment requires the same signed residual at consecutive
    # sections. Apply to the unmodified list so traversal order is immaterial.
    vectors = [sample['burgers_a6'] for sample in stations]
    for i, vector in enumerate(vectors):
        if vector is None:
            continue
        neighbors = vectors[max(0, i-1):i] + vectors[i+1:i+2]
        if vector not in neighbors:
            stations[i].update(type='undetermined', burgers_a6=None,
                               reason='isolated_registry_station')


def _same_class(u, v):
    """Equal up to the sense of the line and an FCC lattice translation (a/6 units)."""
    u, v = np.asarray(u, int), np.asarray(v, int)
    for sense in (1, -1):
        d = u - sense * v
        if not (d % 3).any() and (d // 3).sum() % 2 == 0:
            return True
    return False


def _supported_line(edge, frank, a):
    """The two planes, strip positions and stations of a line that is named from the jumps.

    None for a line the registry itself names, a tetrahedron edge, or a record
    without two planes. ``frank``: Frank loop records by (cluster, loop index).
    """
    if edge.get('registry') is not None or edge.get('line_direction') is None:
        return None
    kind = edge.get('kind', 'meeting')
    if kind == 'frank_edge':
        parent = frank.get(tuple(edge['loops'][0]))
        if parent is None:
            return None
        planes, centroids = [parent['orient_full'], edge['sides'][0]['plane']], [None, None]
    elif kind == 'meeting' and len(edge.get('sides') or []) == 2:
        planes = [side['plane'] for side in edge['sides']]
        centroids = [side.get('strip_centroid') for side in edge['sides']]
    else:
        return None
    normals = [np.rint(n).astype(int) for n in planes]
    axis = np.asarray(edge['line_direction'], float)
    axis /= np.linalg.norm(axis)
    start = (np.asarray(edge['points'][0], float) if edge.get('points') is not None
             else np.asarray(edge['position'], float) - 0.5 * edge['length'] * axis)
    n = _station_count(edge['length'], a)
    width = edge['length'] / n
    centers = [start + (k+.5)*width*axis for k in range(n)]
    # a strip without a recorded centroid (a stream patch) is taken only when no third strip is on the line
    crowded = kind == 'meeting' and edge.get('n_strips', 2) > 2
    return normals, centroids, axis, centers, crowded


def _station_spans(indices, centers, axis, width):
    """Estimated intervals of contiguous positive station cells in the unwrapped image."""
    spans = []
    for i in indices:
        end = (centers[i] + .5 * width * axis).tolist()
        if spans and i == spans[-1]['last_station'] + 1:
            spans[-1]['last_station'] = i
            spans[-1]['points'][1] = end
        else:
            start = (centers[i] - .5 * width * axis).tolist()
            spans.append(dict(first_station=i, last_station=i, points=[start, end]))
    return spans


def support(cascade, loops, junctions, box, a):
    """Second field reading on the lines that are named from the measured jumps (in place).

    A junction between two fault strips takes its vector from the jumps of the two
    strips, and a split vacancy Frank edge from the reaction b_F = stair-rod +
    Shockley. The stacking registry reads the same line independently: the side on
    which the fault ends on each plane fixes the residual up to a lattice
    translation. It is local corroboration from a second measurement: it needs a
    fully reversed fault on both planes at a station, so it is silent on most of
    these lines, and its silence never removes a name. A reading supports the
    vector at the stations that gave it, not the extent of the line. In one case
    it makes a line: a record the jump rule left 'provisional' or 'inferred'
    can become a 'junction'
    (``local_support: 'stacking_registry'``) when the registry reads the same
    vector on these two faults. Bond-defined endpoints can still be absent.
    Each record gets ``stacking_support`` with what it says:

      'same'          the residual read on this record's two faults is its vector
      'same_class'    it differs from the vector by a lattice translation
      'differs'       it is another class
      'mixed'         stations on these faults read different classes
      'other_strips'  only faults of other strips on the line are fully reversed
                      (a line where two loops touch holds up to six strips)
      'unattributed'  a reading exists, but one strip of the record is a stream
                      patch with no recorded position and the line holds more
                      than two strips
      'silent'        no station gives a reading: on one plane or both the reversed
                      fault is absent, incomplete, or present on both sides or on
                      an adjacent layer (the note does not say which)

    Records without the native registry get no entry. Returns the counts of the
    named records by reading.
    """
    rows = cascade.get('fcc_stacking_registry')
    counts = {}
    if rows is None or np.any(box <= 0):
        return counts
    field = np.asarray(rows, float).reshape(-1, 7)
    frank = {(str(cid), i): lp for kind, cid, i, lp, _, _ in loops if kind == 'frank'}
    for edge in junctions:
        line = _supported_line(edge, frank, a)
        if line is None:
            continue
        normals, centroids, axis, centers, crowded = line
        n = len(centers)
        # a reading counts for this record when the fault ends on the side where its strip lies
        read, unplaced, mine = 0, 0, []
        exact_stations = []
        target = np.asarray(edge['burgers_a6'], int) if edge.get('burgers_a6') is not None else None
        for station, center in enumerate(centers):
            rays = [_face(field, center, axis, normal, box, a)[0] for normal in normals]
            if None in rays:
                continue
            vector = _residual(normals, rays)
            if vector is None:
                continue
            read += 1
            own, placed = True, True
            for ray, normal, centroid in zip(rays, normals, centroids):
                if centroid is None:
                    placed &= not crowded
                    continue
                delta = np.asarray(centroid, float) - center
                delta -= box * np.rint(delta / box)
                # a strip centred on the line lies on neither side of it
                own &= bool(ray * (delta @ np.cross(axis, normal)) > LATTICE_SLACK * a)
            if own and placed:
                mine.append(vector)
                if target is not None and (np.array_equal(vector, target) or np.array_equal(vector, -target)):
                    exact_stations.append(station)
            elif own:
                unplaced += 1
        if not read:
            rec = dict(reading='silent')
        elif not mine:
            rec = dict(reading='unattributed' if unplaced else 'other_strips')
        elif any(not _same_class(mine[0], v) for v in mine[1:]):
            rec = dict(reading='mixed')
        else:
            now = np.asarray(edge['burgers_a6'], int)
            exact = any(np.array_equal(v, now) or np.array_equal(v, -now) for v in mine)
            rec = dict(reading='same' if exact else ('same_class' if _same_class(mine[0], now) else 'differs'),
                       burgers_a6=mine[0].tolist())
        edge['stacking_support'] = dict(rec, stations=n, stations_read=read, stations_on_these_faults=len(mine))
        # The registry sees both faults at the station, including when the bond
        # evidence alone left the termination or the second strip ambiguous.
        if edge.get('state') in ('provisional', 'inferred') and rec['reading'] == 'same':
            edge.update(state='junction', local_support='stacking_registry')
        if (edge.get('state') == 'junction' and edge.get('local_support') == 'stacking_registry'
                and rec['reading'] == 'same' and exact_stations and edge.get('resolved_points') is None):
            width = edge['length'] / n
            edge['stacking_support'].update(
                station_width=width, estimated_length=len(exact_stations) * width,
                estimated_spans=_station_spans(exact_stations, centers, axis, width))
        if edge.get('state') == 'junction':
            counts[rec['reading']] = counts.get(rec['reading'], 0) + 1
    return counts


def qualify(cascade, loops, junctions, box, a):
    # Older records may carry a local atom crop. Only native registry samples
    # can establish a field reading on replay.
    cascade.pop('fcc_rim_atom_field', None)
    parents = {(str(cid), i): lp for kind, cid, i, lp, _, _ in loops
               if kind == 'frank' and lp.get('loop_type') == 'interstitial'}
    if not parents:
        return junctions
    patches = list(cascade.get('shockley_faults') or [])
    for lp in parents.values():
        patches.extend(lp.get('frank_rim') or [])
        lp['glide_sides']['registry_status'] = 'no_split_edge_proposal'
        for side in lp['glide_sides']['sides']:
            if side.get('stair_rod_a6') is not None:
                side['reaction_stair_rod_a6'] = side.pop('stair_rod_a6')
    for patch in patches:
        parent = patch.get('parent') or {}
        if (str(parent.get('cid')), parent.get('loop_index')) in parents and patch.get('stair_rod_a6') is not None:
            patch['reaction_stair_rod_a6'] = patch.pop('stair_rod_a6')

    rows = cascade.get('fcc_stacking_registry')
    field = None if rows is None or np.any(box <= 0) else np.asarray(rows, float).reshape(-1, 7)
    out = []
    for edge in junctions:
        key = edge['loops'][0] if edge.get('kind') == 'frank_edge' else None
        if key not in parents:
            out.append(edge)
            continue
        parent = parents[key]
        parent['glide_sides']['registry_status'] = 'sampled' if field is not None else 'registry_unavailable'
        normals = [np.rint(n).astype(int) for n in (parent['orient_full'], edge['sides'][0]['plane'])]
        axis = np.asarray(edge['line_direction'], float)
        axis /= np.linalg.norm(axis)
        start = np.asarray(edge['points'][0])
        n = _station_count(edge['length'], a)
        width = edge['length']/n
        stations = [_sample(start + (i+.5)*width*axis, axis, normals, field, box, a) for i in range(n)]
        _require_line_extent(stations)
        first = 0
        while first < n:
            sample = stations[first]
            end = first + 1
            while end < n and stations[end]['burgers_a6'] == sample['burgers_a6']:
                end += 1
            p, q = start + first*width*axis, start + end*width*axis
            out.append(dict(edge, type=sample['type'], burgers_a6=sample['burgers_a6'],
                            state='unresolved' if sample['burgers_a6'] is None else 'junction',
                            reaction_stair_rod_a6=edge['burgers_a6'], points=[p.tolist(), q.tolist()],
                            length=(end-first)*width, position=((p+q)/2).tolist(),
                            registry=dict(method='two_terminating_faults', stations=stations[first:end])))
            first = end
    return out
