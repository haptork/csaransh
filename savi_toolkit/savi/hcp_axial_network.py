"""Joint compact-core and fault-boundary reconstruction for basal interstitial discs."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import LineString, MultiPoint, Polygon
from shapely.ops import unary_union

from .hcp_layer_patches import _runs, _wrap


def measure(cascade, centre, path, atoms):
    """Local first-neighbour distortion and signed ABC stacking in laboratory coordinates."""
    a, c = cascade['lat_param'], cascade['lat_c']
    box = np.asarray(cascade['box'][:3])
    relative = _wrap(atoms-centre, box)
    extent = np.max(np.abs(path-centre), axis=0) + [5*a, 5*a, 5*c]
    xyz = centre + relative[(np.abs(relative)<extent).all(axis=1)]
    if len(xyz)<13:
        return {}
    distance, index = cKDTree(xyz).query(xyz, k=13)
    bonds = xyz[index[:, 1:]]-xyz[:, None]
    vertical = bonds[:, :, 2]
    phase = np.exp(3j*np.arctan2(bonds[:, :, 1], bonds[:, :, 0]))
    up = (phase*(vertical>.29*c)).sum(1)/3
    down = (phase*(vertical<-.29*c)).sum(1)/3
    flat = (abs(vertical)<.22*c).sum(1)
    disorder = (2-np.minimum(abs(up),1)-np.minimum(abs(down),1)
                +.3*abs(flat-6)+distance[:, 1:].std(axis=1)/(.11*a))
    # Exclude crop boundaries, where the first-neighbour shell is incomplete.
    keep = (np.abs(xyz-centre)<extent-1.5*a).all(axis=1)
    weights = np.exp(-((distance[:,1:]-a)/(.17*a))**2)*(distance[:,1:]<1.18*a)
    upper = weights*(vertical>.27*c)
    lower = weights*(vertical<-.27*c)
    u = (upper*phase).sum(1)/np.maximum(.01,upper.sum(1))
    d = (lower*phase).sum(1)/np.maximum(.01,lower.sum(1))
    fault = keep & ((u*d.conj()).real<-.55) & (np.minimum(upper.sum(1),lower.sum(1))>1.6)
    return dict(core=xyz[keep & (disorder>1.4)].tolist(),
                stacking=np.c_[xyz[fault],np.sign(u[fault].imag)].tolist())


def signature(cascade, cid, centre, path):
    cache = cascade.setdefault('hcp_axial_signatures', {})
    # Several independent discs can share a defect cluster.
    key = str(cid) + ':' + ','.join(f'{v:.3f}' for v in centre)
    if key in cache:
        return cache[key]
    source = cascade.get('_hcp_axial_atom_path')
    if not source:
        return None
    try:
        from savi_studio.formats import iter_frames
        frames = iter_frames(source)
        frame = next(frames)
        if next(frames, None) is not None or len(frame['positions'])!=cascade.get('n_atoms_read'):
            return None
        if frame.get('box') and not np.allclose(frame['box'],cascade['box'][:3],atol=.02,rtol=0):
            return None
        cell = np.asarray(frame['cell'])
        if cell.shape != (3, 3) or not np.allclose(cell, np.diag(np.diag(cell)), atol=1e-6):
            return None
        result = measure(cascade, centre, path, np.asarray(frame['positions']))
    except (ImportError, OSError, ValueError, IndexError, StopIteration, UnicodeError):
        return None
    cache[key] = result
    return result


def _domains(stack, sites, names, a, c):
    """Signed basal stacking patches with nearby, matching tilted crowdions."""
    if len(stack)<3:
        return []
    xyz, sign = stack[:,:3],stack[:,3]
    half = np.asarray([str(n).startswith('h') for n in names])
    from scipy.sparse import coo_matrix
    pairs = cKDTree(xyz).query_pairs(1.65*a,output_type='ndarray')
    pairs = pairs[sign[pairs[:,0]]==sign[pairs[:,1]]]
    graph = coo_matrix((np.ones(len(pairs)), pairs.T),shape=(len(xyz),len(xyz)))
    _, labels = connected_components(graph,directed=False)
    by_sign = {}
    for label in np.unique(labels):
        group = xyz[labels==label]
        if len(group)<3:
            continue
        _, singular, axes = np.linalg.svd(group-group.mean(0),full_matrices=False)
        if singular[1]<.65*a or abs(axes[-1,2])<np.cos(np.pi/6):
            continue
        tree = cKDTree(group)
        near = half & (tree.query(sites)[0]<2*a)
        if near.sum()<3:
            continue
        variants, counts = np.unique(names[near].astype(str),return_counts=True)
        variant = variants[counts.argmax()]
        members = sites[(names==variant) & (tree.query(sites)[0]<2*a)]
        support = np.vstack((group,members))
        hull = MultiPoint(support[:,:2]).convex_hull.buffer(.7*a)
        by_sign.setdefault((int(sign[labels==label][0]),variant),[]).append((hull,support))
    out = []
    for (sign, variant), parts in by_sign.items():
        merged = unary_union([p for p,_ in parts])
        for face in getattr(merged,'geoms',[merged]):
            pts = np.vstack([q for p,q in parts if p.intersects(face)])
            out.append((face,pts,sign,variant))
    return out


def _smooth_boundary(poly, a):
    edge = poly.exterior
    n = max(12,int(np.ceil(edge.length/(a/3))))
    xy = np.asarray([edge.interpolate(i/n,normalized=True).coords[0] for i in range(n)])
    return gaussian_filter1d(xy,1.5,axis=0,mode='wrap')


def _piece(points, family):
    length = np.linalg.norm(np.diff(points,axis=0),axis=1).sum()
    names = {'c':'<0001>, compact axial core','half':'Frank 1/6<20-23>, fault boundary',
             'p':'Shockley 1/3<10-10>, stacking-domain boundary'}
    return dict(role='rim' if family!='p' else 'division',cls=family,name=names[family],
                points=points.tolist(),length=float(length),closed=False)


def display_path(points, spacing):
    """Average sub-lattice kinks at uniform arc distance, fixing both junctions."""
    points = np.asarray(points, float)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    if arc[-1] < spacing or len(points) < 3:
        return points.tolist()
    n = int(np.ceil(3 * arc[-1] / spacing))
    station = np.linspace(0, arc[-1], n+1)
    sampled = np.column_stack([np.interp(station,arc,xyz) for xyz in points.T])
    # Subtract the chord so an odd reflection at the ends fixes the junctions
    # and preserves the slope of a straight branch.
    chord = points[0] + (points[-1]-points[0]) * (station/arc[-1])[:,None]
    residual = sampled-chord
    pad = n
    extended = np.pad(residual, ((pad,pad),(0,0)), mode='reflect', reflect_type='odd')
    smoothed = gaussian_filter1d(extended, spacing/(arc[-1]/n), axis=0)[pad:pad+n+1] + chord
    smoothed[[0,-1]] = points[[0,-1]]
    return smoothed.tolist()


def network(ring, ds, sites, names, a, c, record, layer_support):
    """Branches are cut from common paths; every junction uses one shared XYZ point."""
    core = np.asarray(record.get('core',[]),float).reshape(-1,3)
    if not len(core):
        return [], []
    stack = np.asarray(record.get('stacking',[]),float).reshape(-1,4)
    # Select patches at the parent rim. A detached fault inside the projection
    # cannot supply a junction to the parent line.
    domains = [d for d in _domains(stack,sites,names,a,c)
               if d[0].distance(LineString(ring[:,:2]))<1.5*a]
    ring = ring.copy()
    spread = np.full(len(ds),np.inf)
    share = np.zeros(len(ds))
    for i,q in enumerate(ring[:-1]):
        dist = np.linalg.norm(core[:,:2]-q[:2],axis=1)
        pick = dist <= 2.25*a
        if pick.sum()>=3:
            w = np.exp(-.5*(dist[pick]/(1.35*a))**2)
            mean = np.average(core[pick],axis=0,weights=w)
            spread[i] = np.sqrt(np.average((core[pick,2]-mean[2])**2,weights=w))
            ring[i] = mean
        w = np.exp(-.5*((sites[:,:2]-q[:2])**2).sum(1)/(1.4*a)**2)
        share[i] = w[names=='c'].sum()/max(w.sum(),1e-10)
    ring[-1] = ring[0]
    used = np.zeros(len(ds),bool)
    nodes = {}
    pieces = []
    if domains:
        # Bridge the unresolved core width between adjacent opposite stackings.
        # Keep disconnected faults as separate objects.
        merged = unary_union([d[0].buffer(.65*a) for d in domains])
        for blob in sorted(getattr(merged,'geoms',[merged]),key=lambda p:-p.area):
            local = [d for d in domains if blob.intersects(d[0])]
            face = blob.buffer(-.65*a)
            if not isinstance(face,Polygon):
                continue
            xy = _smooth_boundary(face,a)
            support = np.vstack([d[1] for d in local])
            distance = np.linalg.norm(xy[:,None,:]-support[None,:,:2],axis=2)
            w = np.exp(-.5*(distance/(1.35*a))**2)
            z = (w@support[:,2])/np.maximum(w.sum(1),1e-12)
            boundary = np.c_[xy,z]
            # The stacked atoms are inside the fault. The distorted first
            # neighbour shells locate its edge height, including inclined cores.
            for point in boundary:
                dr = core-point
                near = (np.linalg.norm(dr[:,:2],axis=1)<1.6*a) & (abs(dr[:,2])<2.5*c)
                if near.sum()>=3:
                    weight = np.exp(-.5*(dr[near,:2]**2).sum(1)/a**2)
                    point += np.average(dr[near],axis=0,weights=weight)
            xy = boundary[:,:2]
            # The two extrema along the parent rim are where the compact and
            # split cores meet. All three adjoining branches inherit their nodes.
            dist, idx = cKDTree(ring[:-1,:2]).query(xy)
            eligible = np.where(dist<2.5*a)[0]
            if len(eligible)<2:
                continue
            ordered = eligible[np.argsort(idx[eligible])]
            gap = np.argmax((np.roll(idx[ordered],-1)-idx[ordered])%len(ds))
            first,last = ordered[(gap+1)%len(ordered)],ordered[gap]
            start,end = idx[first],idx[last]
            span = (start+np.arange((end-start)%len(ds)))%len(ds)
            if len(span)<2 or len(span)>=len(ds)/2 or used[span].any():
                continue
            used[span]=True
            nodes[start],nodes[end]=boundary[first],boundary[last]
            cuts = [first,last]
            # Adjacent half-step variants separated by 60 degrees differ by one
            # basal p vector. The trace follows their local equidistance seam.
            if len(local)==2:
                left,right=local
                adj=(int(left[3][1:])-int(right[3][1:]))%6 in (1,5)
                if left[2]!=right[2] and adj:
                    left_tree = cKDTree(left[1][:, :2])
                    right_tree = cKDTree(right[1][:, :2])

                    def signed(q):
                        return left_tree.query(q)[0] - right_tree.query(q)[0]
                    side=signed(xy)
                    cross=np.flatnonzero((side>0)!=np.roll(side>0,1))
                    if len(cross)==2 and not set(cross).intersection(cuts):
                        p,q=boundary[cross]
                        along=np.linspace(0,1,max(4,int(np.linalg.norm(q-p)/a)*2))[:,None]
                        line=p+(q-p)*along
                        normal=np.array([q[1]-p[1],p[0]-q[0]])
                        normal/=max(np.linalg.norm(normal),1e-8)
                        for j in range(1,len(line)-1):
                            offsets=np.linspace(-a,a,11)
                            cand=line[j,:2]+offsets[:,None]*normal
                            line[j,:2]=cand[np.argmin(abs(signed(cand)))]
                        pieces.append(_piece(line,'p'));cuts.extend(cross)
            cuts=sorted(cuts)
            for i,j in zip(cuts,cuts[1:]+cuts[:1]):
                pieces.append(_piece(boundary[(i+np.arange((j-i)%len(xy)+1))%len(xy)],'half'))
    diffuse = spread>c
    if nodes:
        diffuse &= share<.65
    # Resolve diffuse intervals at the spatial resolution of the core probe.
    for run in _runs(diffuse)[1]:
        if ds[run].sum()<(4.5*a if nodes and diffuse[run[0]] else 2*a):
            diffuse[run]=not diffuse[run[0]]
    keep = ~(used|diffuse)
    for run in _runs(keep)[1]:
        if not keep[run[0]] or ds[run].sum()<2*a:
            continue
        end=(run[-1]+1)%len(ds)
        p=np.vstack((ring[run],ring[end]))
        for at,key in [(0,run[0]),(-1,end)]:
            if key in nodes:
                order=p if at==0 else p[::-1]
                dist=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(order,axis=0),axis=1))]
                order+=np.maximum(0.,1-dist/(2*a))[:,None]*(nodes[key]-order[0])
        segment = _piece(p,'c')
        segment['closed'] = bool(keep.all())
        pieces.append(segment)
    # A broad core can still bound a registered two-layer disc. Complete only
    # the supported perimeter there. Its geometry carries no line measurement.
    parent_spans = []
    remaining = diffuse & ~used & np.isfinite(spread) & layer_support
    for run in _runs(remaining)[1]:
        if remaining[run[0]]:
            end = (run[-1]+1)%len(ds)
            path = np.vstack((ring[run],ring[end]))
            path[0] = nodes.get(run[0],path[0])
            path[-1] = nodes.get(end,path[-1])
            parent_spans.append(display_path(path,a))
    for piece in pieces:
        piece['display_points'] = display_path(piece['points'],a)
    return pieces, parent_spans
