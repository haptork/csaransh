"""Measured HCP side domains and supported, lifted alpha rims.

Read-only core geometry from surviving SAVI triads. A density split and a
closed supported rim are geometric evidence, not physical partial identity.
No construction metadata, viewer curves or external dislocation analysis enters.
"""
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import Delaunay, cKDTree, QhullError
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from .contour_geometry import stable_alpha_shape
from .hcp_complexes import unwrap
from .hcp_domain_graph import extract_hcp_displacement_pairs


def _side_rim(points, indices, basis, a, *, edge_in_a, fold_angle_deg, alpha_in_a, maximum_nonplanarity):
    """Alpha support intersected with measured edge/face witnesses; no hull fallback."""
    p=np.asarray(points,float);uv=(p-p.mean(0))@basis.T
    result=dict(coord_indices=list(map(int,indices)),members=len(p),status='unresolved',
                closed_boundary=False,physical_perimeter_resolved=False)
    if len(p)<6:return dict(result,reason='insufficient_side_support')
    _,singular,axes=np.linalg.svd(p-p.mean(0),full_matrices=False)
    if singular[1]<1e-7*a:return dict(result,reason='collinear_side_support')
    # Local sheet normal need not be parallel to the row/displacement axis.
    normal=axes[-1];result['planarity_ratio']=float(singular[-1]/singular[1])
    try:triangulation=Delaunay(uv)
    except QhullError:return dict(result,reason='degenerate_projected_support')
    faces=[];torn=folded=0
    for tri in triangulation.simplices:
        q=p[tri];edges=q-np.roll(q,1,axis=0)
        if np.linalg.norm(edges,axis=1).max()>edge_in_a*a:
            torn+=1;continue
        n=np.cross(q[1]-q[0],q[2]-q[0]);norm=np.linalg.norm(n)
        if norm<1e-8*a*a or abs(n@normal)/norm<np.cos(np.deg2rad(fold_angle_deg)):
            folded+=1;continue
        face=Polygon(uv[tri])
        if face.area>1e-10*a*a:faces.append(face)
    shape=stable_alpha_shape(uv,alpha_in_a/a)
    shape=shape.intersection(unary_union(faces)) if faces else Polygon()
    def polygon_parts(geometry):
        if geometry.is_empty:return []
        if geometry.geom_type=='Polygon':return [geometry]
        if hasattr(geometry,'geoms'):return [part for g in geometry.geoms for part in polygon_parts(g)]
        return []
    polygons=polygon_parts(shape)
    shape=unary_union(polygons) if polygons else Polygon()
    result.update(accepted_faces=len(faces),excluded_torn_faces=torn,excluded_folded_faces=folded,
                  polygons=len(polygons),holes=sum(len(g.interiors) for g in polygons),
                  projected_area_A2=float(shape.area),sheet_normal=normal.tolist())
    if not polygons:return dict(result,reason='no_supported_surface')
    coverage=np.mean([shape.buffer(1e-7*a).covers(Point(x)) for x in uv]);result['source_coverage']=float(coverage)
    if len(polygons)!=1 or len(polygons[0].interiors):return dict(result,reason='torn_disconnected_or_holed_surface')
    boundary=np.asarray(polygons[0].exterior.coords);distance,nearest=cKDTree(uv).query(boundary)
    if distance.max()>1e-5*a:return dict(result,reason='intersection_created_unwitnessed_boundary_vertex')
    rim=p[nearest];steps=np.linalg.norm(np.diff(rim,axis=0),axis=1)
    result.update(rim_coord_indices=[int(indices[i]) for i in nearest],rim_points=rim.tolist(),
                  maximum_rim_step_in_a=float(steps.max()/a),rim_length_A=float(steps.sum()))
    if coverage<.9:return dict(result,reason='incomplete_side_coverage')
    if steps.max()>edge_in_a*a+1e-7*a:return dict(result,reason='unsupported_rim_jump')
    if result['planarity_ratio']>maximum_nonplanarity:return dict(result,reason='folded_or_nonplanar_side')
    return dict(result,status='supported_closed_geometric_rim',reason='contiguous_measured_surface_boundary',closed_boundary=True)


def fit_hcp_side_domains(cascade, *, bandwidth_in_a=.6, minimum_axis_fraction=.75,
                         maximum_valley_ratio=.65, minimum_overlap=.5,
                         edge_in_a=1.8, fold_angle_deg=40., alpha_in_a=.6, maximum_nonplanarity=.35):
    """Fit two occupied sides along the principal measured triad displacement axis.

    Returns diagnostics even when a split is rejected. A side split requires a
    substantial density dip, balanced populations, coherent measured axes and
    overlapping projected support. Rims use real 3D source vertices and reject
    torn, folded, holed or disconnected surfaces. Input cascade is never mutated.
    Thresholds are explicit geometric conventions, not physical ground truth.
    """
    if str(cascade.get('structure','')).lower()!='hcp':return None
    a=float(cascade.get('lat_param',0));box=np.asarray(cascade.get('box',[]),float)
    thresholds=[bandwidth_in_a,minimum_axis_fraction,maximum_valley_ratio,minimum_overlap,edge_in_a,fold_angle_deg,alpha_in_a,maximum_nonplanarity]
    if (not np.isfinite(a) or a<=0 or box.shape!=(3,) or not np.isfinite(box).all() or np.any(box<=0)
        or not np.isfinite(thresholds).all() or bandwidth_in_a<=0 or edge_in_a<=0 or alpha_in_a<=0
        or not 0<minimum_axis_fraction<=1 or not 0<maximum_valley_ratio<1
        or not 0<=minimum_overlap<=1 or not 0<fold_angle_deg<90 or not 0<maximum_nonplanarity<1):raise ValueError('invalid measured HCP geometry or side thresholds')
    coords=cascade.get('coords',[]);groups={}
    decoded=extract_hcp_displacement_pairs(cascade,min_displacement_in_a=.1)
    for pair in decoded['pairs']:
        if pair['role']=='surviving_dumbbell' and pair['cluster']!='-1':
            i=pair['coord_index'];groups.setdefault(pair['cluster'],[]).append((i,np.asarray(coords[i][:3],float),np.asarray(pair['axis'])))
    output=[]
    for cluster,units in sorted(groups.items()):
        item=dict(cluster=cluster,members=len(units),accepted=False,physical_perimeter_resolved=False,
                  partial_branches_extracted=False)
        if len(units)<12:output.append(dict(item,reason='insufficient_triad_support'));continue
        ids=np.array([u[0] for u in units]);p=unwrap(np.array([u[1] for u in units]),box);v=np.array([u[2] for u in units])
        w,axes=np.linalg.eigh(v.T@v/len(v));axis=axes[:,-1]
        if axis[np.argmax(abs(axis))]<0:axis=-axis
        item.update(axis=axis.tolist(),axis_tensor_eigenvalues=w.tolist(),axis_fraction=float(w[-1]))
        if w[-1]<minimum_axis_fraction:
            output.append(dict(item,reason='incoherent_displacement_axis'));continue
        q=(p-p.mean(0))@axis;basis=np.linalg.svd(axis.reshape(1,3),full_matrices=True)[2][1:]
        # Bounded one-dimensional histogram avoids an N x grid density array.
        bins=min(4096,max(128,int(np.ptp(q)/a*24)))
        counts,edges=np.histogram(q,bins=bins,range=(q.min()-a,q.max()+a))
        grid=.5*(edges[:-1]+edges[1:]);spacing=grid[1]-grid[0]
        density=gaussian_filter1d(counts.astype(float),bandwidth_in_a*a/spacing,mode='constant')
        peaks,_=find_peaks(density,prominence=.1*density.max(),distance=max(1,int(a/spacing)))
        candidates=[]
        for left in peaks:
            for right in peaks:
                if right<=left or grid[right]-grid[left]<2*a:continue
                cut=left+int(np.argmin(density[left:right+1]));mask=q<grid[cut];balance=min(mask.sum(),(~mask).sum())/len(q)
                if balance<.2:continue
                ratio=float(density[cut]/min(density[left],density[right]));candidates.append((ratio,-balance,cut,mask))
        item.update(axis=axis.tolist(),axis_tensor_eigenvalues=w.tolist(),axis_fraction=float(w[-1]))
        if not candidates:output.append(dict(item,reason='no_balanced_two_peak_density_split'));continue
        ratio,_,cut,mask=min(candidates,key=lambda x:x[:3]);sides=[];shapes=[]
        for select in [mask,~mask]:
            side=_side_rim(p[select],ids[select],basis,a,edge_in_a=edge_in_a,fold_angle_deg=fold_angle_deg,alpha_in_a=alpha_in_a,maximum_nonplanarity=maximum_nonplanarity);sides.append(side)
            uv=(p[select]-p.mean(0))@basis.T;shapes.append(stable_alpha_shape(uv,alpha_in_a/a))
        denominator=min(s.area for s in shapes);overlap=float(shapes[0].intersection(shapes[1]).area/denominator) if denominator>0 else 0.
        accepted=bool(w[-1]>=minimum_axis_fraction and ratio<=maximum_valley_ratio and overlap>=minimum_overlap)
        item.update(accepted=accepted,reason='measured_two_side_support' if accepted else 'two_side_admission_unresolved',
                    valley_ratio=ratio,split_coordinate_A=float(grid[cut]),side_overlap_fraction=overlap,
                    side_separation_A=float(abs(q[mask].mean()-q[~mask].mean())),sides=sides,
                    two_supported_closed_boundaries=bool(accepted and all(s['closed_boundary'] for s in sides)))
        output.append(item)
    return dict(method='measured_triad_axis_density_sides',clusters=output,
                thresholds=dict(bandwidth_in_a=bandwidth_in_a,minimum_axis_fraction=minimum_axis_fraction,
                maximum_valley_ratio=maximum_valley_ratio,minimum_overlap=minimum_overlap,
                edge_in_a=edge_in_a,fold_angle_deg=fold_angle_deg,alpha_in_a=alpha_in_a,maximum_nonplanarity=maximum_nonplanarity),
                changes_input=False,physical_partial_identity_established=False,
                uncovered_sia_indices=decoded['uncovered_sia_indices'],vacancy_indices=decoded['vacancy_indices'])
