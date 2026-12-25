"""Resolve the exposed rim of a basal, two-layer interstitial disc on its registered atoms."""
import numpy as np
from scipy.spatial import cKDTree

from .composite_caps import _Hcp, composite_defects
from .hcp_collective import _plane
from .hcp_layer_patches import _closed_path, _runs, _wrap


def layer_cells(cascade, cid, centre, box, a):
    """Net atoms per basal cell. Cycle A/B/C to check the arbitrary cell boundary."""
    basis = a * np.array([[1., 0.], [.5, np.sqrt(3.) / 2]])
    inverse = np.linalg.inv(basis)
    rows = [cascade['coords'][i] for i in cascade['clusters'][cid]]
    xy = np.asarray([r[:2] for r in rows], float)
    xy = centre[:2] + _wrap(xy - centre[:2], box[:2])
    weights = np.asarray([1 if r[3] else -1 for r in rows])
    origin = np.asarray(cascade['origin'][:2]) * [a, np.sqrt(3.) * a]
    offset = basis.sum(axis=0) / 3
    cells = []
    for phase in range(3):
        base = origin + phase * offset
        frac = (xy - base) @ inverse
        nearest = frac[None, :, :] - np.arange(3)[:, None, None] / 3
        key = np.rint(nearest)
        dr = (nearest - key) @ basis
        site = (dr * dr).sum(axis=2).argmin(axis=0)
        indices, inv = np.unique(key[site, np.arange(len(xy))].astype(int), axis=0, return_inverse=True)
        net = np.bincount(inv, weights=weights)
        pos = indices @ basis + base + offset
        cells.append((pos[net == 1], pos[net >= 2]))
    return cells


def _near(points, query, reach, minimum):
    if len(points) < minimum:
        return np.zeros(len(query), bool)
    return cKDTree(points).query(query, k=[minimum])[0][:, 0] <= reach


def _sample(path, step):
    ar = np.r_[0., np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    # Preserve the original vertices as well as the measurement stations.
    s = np.unique(np.r_[ar, np.arange(0., ar[-1], step)])
    points = np.column_stack([np.interp(s, ar, x) for x in path.T])
    return points, np.diff(s)


def _neighbour_faces(layer, reach, dimensions):
    """Basal triangles whose three edges have local support in the specified dimensions."""
    from scipy.spatial import Delaunay, QhullError
    from shapely.geometry import Polygon

    if len(layer) < 3:
        return []
    try:
        triangles = Delaunay(layer[:, :2]).simplices
    except QhullError:
        return []
    faces = []
    for triangle in layer[triangles]:
        points = triangle[:, :dimensions]
        if np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1).max() <= reach:
            faces.append(Polygon(triangle[:, :2]))
    return faces


def _fault_surfaces(sites, names, a, c):
    """Triangulate adjacent crowdions on a basal layer. A single row has no interior."""
    from shapely.ops import unary_union

    surfaces = []
    for name in sorted(set(str(n) for n in names if str(n).startswith('h'))):
        points = sites[names == name]
        if len(points) < 4:
            continue
        # Separate layers before projecting. Duplicate projected sites can belong to
        # different faults. A seed window spans one basal interlayer spacing.
        for z in np.unique(np.round(points[:, 2] / (c/4)) * (c/4)):
            layer = points[np.abs(points[:, 2]-z) <= .31*c]
            if len(layer) < 4:
                continue
            faces = _neighbour_faces(layer, 1.55*a, 2)
            if not faces:
                continue
            mesh = unary_union(faces)
            for part in getattr(mesh, 'geoms', [mesh]):
                # Require a complete interior site with neighbours on every side.
                if not part.buffer(-.8*a).is_empty:
                    surfaces.append((part, z, name))
    return surfaces


def _bank_segments(path, sites, names, a, c):
    """Trace both boundaries of a fault patch and join them to the compact rim."""
    from shapely.ops import unary_union
    from scipy.sparse.csgraph import connected_components

    surfaces = _fault_surfaces(sites, names, a, c)
    if not surfaces:
        return []
    connected = [[abs(z-w) <= .6*c and p.distance(q) <= a
                  for q, w, _ in surfaces] for p, z, _ in surfaces]
    _, labels = connected_components(np.asarray(connected))
    ring, ds = _sample(path, a/2)
    tree = cKDTree(ring[:-1, :2])
    banks = []
    for label in np.unique(labels):
        parts = [surfaces[i] for i in np.flatnonzero(labels == label)]
        # Adjacent variants can belong to the same fault. Extend the seed only
        # through occupied triangles at its height, never across a gap in the atoms.
        seed = unary_union([p for p, _, _ in parts])
        level = np.median([z for _, z, _ in parts])
        half = np.asarray([str(n).startswith('h') for n in names])
        layer = sites[half & (np.abs(sites[:, 2]-level) <= .6*c)]
        faces = [seed, *_neighbour_faces(layer, 1.6*a, 3)]
        mesh = unary_union(faces)
        region = unary_union([p.buffer(.48*a) for p in getattr(mesh,'geoms',[mesh])
                              if p.intersection(seed).area > 0])
        for face in getattr(region, 'geoms', [region]):
            boundary = np.asarray(face.simplify(.18*a).exterior.coords)[:-1]
            z = np.median([height for p, height, _ in parts if p.distance(face) < a])
            near = sites[np.asarray([str(n).startswith('h') for n in names]) & (np.abs(sites[:, 2]-z) < .65*c)]
            if not len(near):
                continue
            heights = near[cKDTree(near[:, :2]).query(boundary)[1], 2]
            poly = np.column_stack((boundary, heights))
            dist, idx = tree.query(boundary)
            eligible = np.flatnonzero((dist < 2*a) & (abs(heights-ring[idx, 2]) < 1.5*c))
            if len(eligible) < 2:
                continue
            ordered = eligible[np.argsort(idx[eligible])]
            stations = idx[ordered]
            gap = np.argmax((np.roll(stations, -1)-stations) % len(ds))
            first, last = ordered[(gap+1)%len(ordered)], ordered[gap]
            start, end = idx[first], idx[last]
            extent = (end-start)%len(ds)
            if extent < 2 or extent >= len(ds)/2:
                continue
            def walk(begin, finish):
                indices = (begin+np.arange((finish-begin)%len(poly)+1))%len(poly)
                return poly[indices]
            banks.append((start, end, walk(first,last), walk(last,first)[::-1]))
    if not banks:
        return []
    used = np.zeros(len(ds), bool)
    junctions = {}
    pieces = []
    def segment(p, half):
        return dict(role='rim', cls='half' if half else 'c',
                    name='Frank 1/6<20-23>, measured fault bank' if half else '<0001>, two-layer rim',
                    closed=False, points=p.tolist(), length=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()))
    for start, end, outer, inner in sorted(banks, key=lambda b: -len(b[2])-len(b[3])):
        run = (start+np.arange((end-start)%len(ds)))%len(ds)
        if used[run].any() or start in junctions or end in junctions:
            continue
        used[run] = True
        junctions[start], junctions[end] = outer[0], outer[-1]
        pieces.extend([segment(outer,True), segment(inner,True)])
    # Beyond the split, follow the compact line only while the adjacent
    # two-layer population is still present in three dimensions.
    midpoints = (ring[:-1]+ring[1:])/2
    compact = _near(sites[names == 'c'], midpoints, 2.5*a, 3)
    for run in _runs(compact)[1]:
        if not compact[run[0]] and ds[run].sum() < a:
            compact[run] = True
    used |= ~compact
    for run in _runs(used)[1]:
        if used[run[0]] or ds[run].sum() < 2*a:
            continue
        end = (run[-1]+1)%len(ds)
        p = np.vstack((ring[run],ring[end]))
        for at, key in ((0, run[0]), (-1, end)):
            if key in junctions:
                ordered = p if at == 0 else p[::-1]
                delta = junctions[key]-ordered[0]
                along = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(ordered,axis=0),axis=1))]
                ordered += np.maximum(0., 1-along/(2*a))[:,None]*delta
        pieces.append(segment(p,False))
    return pieces


def axial_segments(cascade, cid, loop):
    """Partition the rim where a coherent one-layer patch overtakes the axial members.

    Separate partial banks require a layer-resolved fault surface with measurable width.
    """
    a, c = cascade['lat_param'], cascade['lat_c']
    box = np.asarray(cascade['box'][:3], float)
    if not np.all(box > 0) or cascade.get('origin') is None:
        return None
    path = _closed_path(loop['points'], box)
    if path is None:
        return None
    normal, area = _plane(path, box)
    if normal is None or abs(normal[2]) < np.cos(np.pi / 6) or area < 9 * a * a:
        return None
    centre = path[:-1].mean(axis=0)
    obj = composite_defects(cascade, cid, loop.get('coord_indices', []), a, c)
    if not obj:
        return None
    lattice = _Hcp(a, c)
    names = np.asarray([lattice.read(ax) if not v else None for ax, v in zip(obj['axes'], obj['vac'])])
    half = np.asarray([str(n).startswith('h') for n in names])
    if half.sum() < 3 or (names == 'c').sum() < 3:
        return None
    sites = centre + _wrap(obj['sites'] - centre, box)
    cells = layer_cells(cascade, cid, centre, box, a)
    # The core must contain a patch of at least three double-occupied basal cells.
    if sum(_near(two, centre[None, :2], 2.5*a, 3)[0] for _, two in cells) < 2:
        return None
    pts, arc = _sample(path, a/2)
    mid = (pts[:-1] + pts[1:])/2
    # Limit the vote to the measured basal neighbourhood, including the height of
    # each displaced site. Distant sheets in the same projection cast no vote.
    ray = cKDTree(sites[:, :2])
    votes = []
    for q in mid:
        ii = np.array(ray.query_ball_point(q[:2], 2.5*a), int)
        ii = ii[np.abs(sites[ii, 2] - q[2]) <= 2*c]
        d2 = np.sum((sites[ii, :2] - q[:2])**2, axis=1)
        w = np.exp(-d2 / (2*(1.25*a)**2))
        votes.append(half[ii].sum() >= 3 and w[half[ii]].sum() > w[~half[ii]].sum())
    tongues = sum(_near(one, mid[:, :2], 2.5*a, 3) & _near(two, mid[:, :2], 4*a, 3)
                  for one, two in cells)
    split = np.asarray(votes) & (tongues >= 2)
    # A stretch must persist over two basal spacings. An isolated corner or a
    # single noisy neighbour cannot open a full-vector contour.
    for run in _runs(split)[1]:
        if split[run[0]] and arc[run].sum() < 2*a:
            split[run] = False
    for run in _runs(split)[1]:
        if not split[run[0]] and arc[run].sum() < a and split.any():
            split[run] = True
    if not split.any() or split.all():
        return None
    from .hcp_axial_network import signature, network
    atom_signature = signature(cascade, cid, centre, path)
    segs, parent_spans = [], []
    if atom_signature:
        radial = mid[:, :2] - centre[:2]
        inward = mid[:, :2] - a * radial / np.maximum(np.linalg.norm(radial,axis=1)[:, None],1e-8)
        support = sum(_near(two,inward,2.5*a,3).astype(int) for _, two in cells) >= 2
        segs, parent_spans = network(pts, arc, sites, names, a, c, atom_signature, support)
    if not segs:
        segs = _bank_segments(path, sites, names, a, c)
    if not segs:
        # Single-row tilts locate breaks in the axial reading but do not locate
        # the two boundaries of a fault. Keep only the locally axial stretches.
        for run in _runs(split)[1]:
            if split[run[0]]:
                continue
            p = np.vstack((pts[run], pts[run[-1]+1]))
            segs.append(dict(role='rim', cls='c', name='<0001>, two-layer rim',
                             closed=False, length=float(arc[run].sum()), points=p.tolist()))
    return dict(source='basal_axial_rim', name='Partly transformed basal c rim',
                statement='Paired partials follow the two sides of a layer-resolved crowdion patch. '
                          'Where its width is unresolved only the supported c stretches are counted.',
                segments=segs, n_segments=len(segs), rim_length=sum(s['length'] for s in segs),
                diffuse_parent_spans=parent_spans, registrations=3, minimum_stretch_A=2*a)


def _satellites(cascade, cid, group, parents):
    """Associate a one-layer component only with a spatially overlapping axial disc."""
    from .hcp_layer_patches import (DZ_HALF_TOL, _inside, _too_few_atoms, cluster_readings,
                                    column_stack, contour_readings)
    from .parent_directions import hcp_table
    a, c = cascade['lat_param'], cascade['lat_c']
    box = np.asarray(cascade['box'][:3], float)
    available = [l for l in group if l.get('burgers_type') == '<0001>' and l.get('loop_type') == 'interstitial'
                 and not l.get('composite_child') and not l.get('small_unread')
                 and (l.get('collective') or {}).get('verdict') != 'not collective']
    if not available or len(group) < 2:
        return
    reads = cluster_readings(cascade, cid, hcp_table(a, c))
    # A footprint from the same disc is an independent line only where its
    # own members resolve a second fault surface in three dimensions.
    for par in parents:
        record = par.get('composite') or {}
        transformed = record.get('source') == 'basal_axial_rim'
        ring = _closed_path(par['points'], box)
        centre = ring[:-1].mean(axis=0)
        parent_sites = np.asarray([r[2] for r in contour_readings(par, reads)])
        if not len(parent_sites):
            continue
        parent_sites = centre + _wrap(parent_sites-centre, box)
        for lp in group:
            if lp is par or lp.get('composite_child'):
                continue
            patch = lp.get('layer_patches') or {}
            if patch.get('verdict') not in ('one_layer','one_layer_fragmented'):
                continue
            own = contour_readings(lp, reads)
            if not own:
                continue
            pos = centre + _wrap(np.asarray([r[2] for r in own])-centre, box)
            within = _inside(ring[:, :2], pos[:, :2]) | _near(ring[:, :2], pos[:, :2], 2*a, 1)
            if not within.all():
                continue
            if transformed:
                if not _near(parent_sites, pos, 1.5*a, 1).any():
                    continue
            else:
                # A line of tilted members next to an intact disc has a direction,
                # but its own projection must span two rows to bound a fault.
                if lp.get('burgers_type') != '1/6<20-23>' or len(pos)<3:
                    continue
                xy = pos[:, :2]-pos[:, :2].mean(axis=0)
                _, _, axes = np.linalg.svd(xy, full_matrices=False)
                if np.ptp(xy @ axes[-1]) > a/2 or not _near(parent_sites, pos, 2.5*a, 1).all():
                    continue
            labels = np.asarray(['h'+str(r[1]) if str(r[1]).startswith('<20-23>') else '' for r in own])
            if _fault_surfaces(pos, labels, a, c):
                continue
            lp['composite_child'] = dict(parent_cluster=cid, parent_loop_index=par['loop_index'],
                                         role='component of basal disc', reason='no separate layer-resolved fault surface')
            lp['is_significant'] = False
    for lp in available:
        if lp.get('composite_child'):
            continue
        dec = lp.get('layer_patches') or {}
        fragment = dec.get('verdict') == 'one_layer_fragmented'
        if not (fragment or _too_few_atoms(dec.get('atom_budget'))):
            continue
        own = contour_readings(lp, reads)
        if len(own) < 2:
            continue
        q = np.asarray([r[2] for r in own])
        owners = []
        for par in parents:
            if par is lp or par.get('n_sia', 0) <= lp.get('n_sia', 0):
                continue
            ring = _closed_path(par['points'], box)
            if ring is None:
                continue
            pos = ring[0] + _wrap(q - ring[0], box)
            if not _inside(ring[:, :2], pos[:, :2]).all():
                continue
            other = np.asarray([r[2] for r in contour_readings(par, reads)])
            if fragment:
                if (par.get('composite') or {}).get('source') != 'basal_axial_rim' or not len(other):
                    continue
                parent_sites = ring[0] + _wrap(other - ring[0], box)
                if _near(parent_sites, pos, 1.5*a, 1).any():
                    owners.append(par)
            else:
                # A single-layer patch whose partners all belong to the larger cut.
                at_half = lambda dz: np.abs(dz - c/2) <= DZ_HALF_TOL
                if column_stack(q, q, box, at_half) == 0 and column_stack(q, other, box, at_half) == 1:
                    owners.append(par)
        if len(owners) != 1:
            continue
        parent = owners[0]
        if fragment:
            # Keep only arcs with a measured patch of the same variant at its height.
            p = _closed_path(lp['points'], box)
            if p is None:
                continue
            pts, arc = _sample(p, a/2)
            mid = (pts[:-1] + pts[1:])/2
            match = np.zeros(len(mid), bool)
            for patch in dec.get('patch_parts', []):
                for _, name, site, _ in own:
                    if name == patch['half_step'] and abs(_wrap(site - [0, 0, patch['z']], box)[2]) <= c/4:
                        match |= np.linalg.norm(_wrap(mid-site, box), axis=1) <= 1.5*a
            segments = []
            for run in _runs(match)[1]:
                if match[run[0]] and arc[run].sum() >= 2*a:
                    path = np.vstack((pts[run], pts[run[-1]+1]))
                    segments.append(dict(role='rim', cls='half', name='Frank 1/6<20-23>, local one-layer patch',
                                         closed=bool(match.all()), length=float(arc[run].sum()), points=path.tolist()))
            if segments:
                _install(lp, dict(source='basal_axial_rim', name='Measured one-layer patch of a transformed disc',
                                  segments=segments, n_segments=len(segments), rim_length=sum(s['length'] for s in segments),
                                  untraced_A=float(arc.sum()-sum(s['length'] for s in segments))))
                continue
        lp['composite_child'] = dict(parent_cluster=cid, parent_loop_index=parent['loop_index'],
                                     role='one-layer component of basal disc', reason=dec.get('verdict') if fragment
                                     else 'all adjacent-layer partners belong to the parent disc')
        lp['is_significant'] = False


def _install(loop, record):
    loop.update(burgers_type='||#', burgers_method='basal_axial_rim', composite=record)
    for key in ('burgers_vector', 'burgers_coeff', 'burgers_magnitude', 'burgers_candidates',
                'burgers_confidence', 'burgers_annotation'):
        loop.pop(key, None)


def apply_axial_rims(cascade):
    if cascade.get('structure') != 'hcp' or not len(cascade.get('co_defects', [])):
        return
    for cid, group in (cascade.get('loops') or {}).items():
        parents = []
        for loop in group:
            if (loop.get('burgers_type') != '<0001>' or loop.get('loop_type') != 'interstitial'
                    or loop.get('composite') or loop.get('composite_child') or loop.get('hcp_composite_role')
                    or loop.get('dissociated') or loop.get('small_unread')
                    or (loop.get('collective') or {}).get('verdict') == 'not collective'):
                continue
            rec = axial_segments(cascade, cid, loop)
            if rec:
                _install(loop, rec)
            normal, area = _plane(loop['points'], cascade['box'])
            if normal is not None and abs(normal[2]) >= np.cos(np.pi/6) and area >= 9*cascade['lat_param']**2:
                parents.append(loop)
        if parents:
            _satellites(cascade, cid, group, parents)
