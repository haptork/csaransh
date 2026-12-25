"""Resolve the transverse support of fragmented HCP components from SAVI primitives.

An atom contributes +1 and a reference site -1. Their signed sum in a column
retains both the net occupancy of dumbbells/vacancies and the *redistribution*
of nominally neutral site–atom pairs. Along a full lattice translation b, the
areal density of lattice rows is rho*|b|. A unit plateau is therefore one net
atom/site per row, with smoothing only in the transverse plane. Projection
discards depth: a closed footprint is not the spatial line of a partial.
"""
import numpy as np
from contourpy import contour_generator
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely import covers, points as make_points
from .hcp_domain_graph import extract_hcp_displacement_pairs
from .hcp_complexes import unwrap


def _directions(a, c):
    # Standard SAVI orthorhombic HCP basis, basal a along x, c along z.
    basal = np.array([[np.cos(t), np.sin(t), 0.] for t in np.arange(6)*np.pi/3])*a
    axial = np.array([0., 0., c])
    vectors = np.vstack((basal[:3], axial, basal+axial))
    return vectors, vectors/np.linalg.norm(vectors, axis=1)[:, None]


def _axis(pairs, centre, box, a, c):
    positions = np.asarray([r['site_position'] for r in pairs])
    disp = np.asarray([r['displacement'] for r in pairs])
    delta = positions-centre
    delta -= box*np.rint(delta/box)
    distance = np.linalg.norm(delta, axis=1)
    vectors, axes = _directions(a, c)
    evidence = []
    for quantile in (.65, .82):
        mask = distance >= np.quantile(distance, quantile)
        z = disp[mask]
        vals, v = np.linalg.eigh(z.T@z)
        alignment = np.abs(axes@v[:, -1])
        best = int(alignment.argmax())
        evidence.append(dict(radial_quantile=quantile, pairs=len(z), direction_index=best,
                             axis_alignment=float(alignment[best]), axial_fraction=float(vals[-1]/max(vals.sum(),1e-30))))
    k = evidence[0]['direction_index']
    coherent = all(e['direction_index']==k and e['pairs']>=10
                            and e['axis_alignment']>=.95 and e['axial_fraction']>=.50 for e in evidence)
    agreed = k >= 4 and coherent
    return (vectors[k] if agreed else None),evidence,('measured' if agreed else 'direction_unresolved')


def _field(p, charges, basis, a, row_density):
    # Bilinear deposit conserves signed count, and avoids jumping a whole
    # grid cell when two opposite contributions are almost coincident.
    step=.25*a; uv=p@basis.T
    lo=(np.floor(uv.min(0)/step)-20)*step
    n=np.ceil((uv.max(0)-lo)/step).astype(int)+21
    if int(n[0])*int(n[1])>2_000_000:return None
    pix=(uv-lo)/step; ij=np.floor(pix).astype(int); frac=pix-ij; grid=np.zeros(n)
    for i in (0,1):
        for j in (0,1):
            weight=(frac[:,0] if i else 1-frac[:,0])*(frac[:,1] if j else 1-frac[:,1])
            np.add.at(grid,(ij[:,0]+i,ij[:,1]+j),charges*weight)
    assert np.isclose(grid.sum(),charges.sum())
    x,y=[lo[j]+step*np.arange(n[j]) for j in (0,1)]
    results=[]
    for width,levels in [(.7,[.5]),(.9,[.35,.5,.65]),(1.1,[.5])]:
        field=gaussian_filter(grid,width*a/step,mode='constant')/(step**2*row_density)
        cg=contour_generator(x=x,y=y,z=field.T,fill_type='OuterOffset')
        for level in levels:
            pts, offsets=cg.filled(level,max(float(field.max())+1.,level+1.))
            polys=[]
            for coords,off in zip(pts,offsets):
                rings=[coords[i:j] for i,j in zip(off[:-1],off[1:])]
                if not rings:continue
                poly=Polygon(rings[0],rings[1:])
                if not poly.is_empty and poly.is_valid and poly.area>0:polys.append(poly)
            polys.sort(key=lambda v:-v.area)
            results.append((width,level,polys))
    return results


def _resolve(cascade):
    if str(cascade.get('structure','')).lower()!='hcp' or not len(cascade.get('co_defects',[])):return None
    a=float(cascade.get('lat_param',0)); c=float(cascade.get('lat_c',0)); L=np.array(cascade.get('box',[]),float)
    if L.shape!=(3,) or np.any(L<=0) or min(a,c)<=0 or not np.isfinite([a,c,*L]).all():return None
    rows=cascade.get('coords',[]); loops=cascade.get('loops',{})
    if not rows or not isinstance(loops,dict):return None
    sign=np.array([1 if r[3]==1 else -1 for r in rows]); alive=np.array([bool(r[5]) for r in rows])
    net=int(sign[alive].sum()); population=int(alive.sum())
    # This release handles an isolated, predominantly single-sign complex.
    # Lower defect counts do not give enough independent columns to resolve a field.
    if abs(net)<24 or abs(net)<.75*population:return None
    typ=int(np.sign(net));selected=np.flatnonzero(alive&(sign==typ))
    ids=np.array([str(r[4]) for r in rows])
    keys,counts=np.unique(ids[selected],return_counts=True)
    cid=str(keys[counts.argmax()])
    if cid=='-1' or max(counts)<.9*len(selected):return None
    source=selected[ids[selected]==cid]
    children=[l for l in loops.get(cid,loops.get(rows[source[0]][4],[]))
              if (l.get('loop_type')=='vacancy')==(typ<0)]
    members=set(map(int,source))
    if len(children)==1:
        # One tiny local patch in a large vacancy complex is not a
        # recovered perimeter. Keep the ordinary single-loop path when
        # the contour accounts for at least half its own signed support.
        attached=members.intersection(children[0].get('coord_indices', ()))
        if len(attached)>=.5*len(source):return None
    if not children and typ>0 and len(source)<36:return None
    # c regions re-assigned inside AnuVikar (row_assignment='auto') already
    # give stronger constituent-specific identification.
    from .row_assignment import c_regions_reassigned
    if c_regions_reassigned(cascade):return None
    orientations=[np.asarray(l.get('orient_full',[])).ravel() for l in children]
    if any(len(u)==4 and np.all(u[:3]==0) and u[3]!=0 for u in orientations):return None
    xyz=np.array([r[:3] for r in rows],float)
    if not np.isfinite(xyz).all():return None
    unwrapped=unwrap(xyz[source],L);centre=unwrapped.mean(0)
    sv=np.linalg.svd(unwrapped-centre,compute_uv=False)
    if len(sv)<3 or sv[1]<a or sv[2]/sv[1]<.20:return None
    children_refs=[dict(cluster=cid,loop_index=int(l.get('loop_index',i))) for i,l in enumerate(children)]
    report=dict(version='savi_signed_columns_v1',cluster=cid,point_type='sia' if typ>0 else 'vacancy',
                population_indices=source.tolist(),cluster_members=len(source),frame_net_excess=net,
                raw_contours=children_refs,physical_branch_count=None,
                interpretation='Net signed column support; depth and individual Burgers circuits are not measured by this projection.')
    # Crop by distance to *measured* support, keeping complete co-defect groups.
    # All required net occupancy must still be accounted for after cropping.
    ends=np.asarray(cascade['co_defects'],int)
    if len(ends)==0 or np.any(np.diff(np.r_[0,ends])<=0) or ends[-1]>len(rows):return None
    start=np.r_[0,ends[:-1]]
    tree=cKDTree(xyz[source]%L,boxsize=L)
    near=tree.query(xyz[start]%L)[0]<=6*a
    mask=np.zeros(len(rows),bool)
    mask[:ends[-1]]=np.repeat(near,np.diff(np.r_[0,ends]))
    if ends[-1]<len(rows):mask[ends[-1]:]=tree.query(xyz[ends[-1]:]%L)[0]<=6*a
    nlocal=int(sign[mask].sum());report['local_net_excess']=nlocal
    if abs(nlocal-net)>max(2,.035*abs(net)):return dict(report,status='incomplete_local_occupancy')
    q=xyz[mask]-centre;q-=L*np.rint(q/L)
    if np.any(np.ptp(q,axis=0)>.94*L):return dict(report,status='ambiguous_periodic_image')
    decoded=extract_hcp_displacement_pairs(cascade)
    if any(g['reason']=='malformed_site_group' and mask[g['start']] for g in decoded['rejected_groups']):
        return dict(report,status='malformed_local_primitives')
    pairs=[r for r in decoded['pairs'] if r['role']=='neutral_threshold' and mask[r['site_index']]]
    report['neutral_pairs']=len(pairs)
    if len(pairs)<48:return dict(report,status='insufficient_displacement_pairs')
    b,ev,mode=_axis(pairs,centre,L,a,c);report['axis_evidence']=ev
    if b is None:return dict(report,status=mode)
    axis=b/np.linalg.norm(b);t=np.eye(3)[np.argmin(abs(axis))];t-=t@axis*axis;t/=np.linalg.norm(t)
    basis=np.array([t,np.cross(axis,t)]);rho_b=4*np.linalg.norm(b)/(np.sqrt(3)*a*a*c)
    fields=_field(q,typ*sign[mask],basis,a,rho_b)
    report.update(axis_direction=axis.tolist(),axis_source=mode)
    if not fields:return dict(report,status='column_grid_too_large')
    ref_area=abs(nlocal)/rho_b
    checks=[];base=None;stable=True
    for width,level,polys in fields:
        if not polys:return dict(report,status='no_closed_level_support')
        poly=polys[0];fraction=poly.area/sum(x.area for x in polys)
        holes=sum(Polygon(ring).area for ring in poly.interiors)
        checks.append(dict(width_a=width,level=level,dominant_fraction=float(fraction),
                           net_area_A2=float(poly.area),holes_area_A2=float(holes),regions=len(polys)))
        if level==.5:
            stable &= fraction>=.90 and holes<.1*ref_area and .65<=poly.area/ref_area<=1.35
            if width==.9:base=poly
        else:stable &= fraction>=.75 and poly.area>=.25*ref_area
    report.update(level_checks=checks,one_translation_area_A2=float(ref_area))
    faithful=min(base.intersection(ps[0]).area/base.union(ps[0]).area
                 for _,lev,ps in fields if lev==.5)
    report['width_iou_min']=float(faithful)
    if not stable or faithful<.8:return dict(report,status='scale_or_topology_unresolved')
    # A single well-supported projected footprint; other islands/holes are
    # recorded above, and are not turned into 3-D lines. Depth is a gauge.
    # Associate local graph components only within the measured footprint.
    # Permit one lattice spacing at its boundary, reflecting column sampling.
    # No connections between different point types or clusters are created.
    uv=(unwrapped-centre)@basis.T
    within=set(map(int,source[covers(base.buffer(a),make_points(uv))]))
    links=[];linked=set()
    for child,ref in zip(children,children_refs):
        assigned=members.intersection(child.get('coord_indices', ()))
        supported=assigned & within
        fraction=len(supported)/len(assigned) if assigned else 0.
        links.append(dict(**ref,surviving_members=len(assigned),inside=len(supported),
                          associated=fraction>=.75,inside_fraction=fraction))
        if fraction>=.75:linked.update(assigned)
        elif len(assigned)>=.1*len(source):
            return dict(report,status='independent_component_outside_projected_support',component_relations=links)
    report.update(component_relations=links,projected_members=len(within),
                  linked_component_members=len(linked),remaining_cluster_members=len(members-linked))
    if typ>0:
        from .hcp_side_domains import fit_hcp_side_domains
        sides=fit_hcp_side_domains(cascade)
        local=next((s for s in sides['clusters'] if s['cluster']==cid),None)
        if local is not None:
            report['side_structure']=local
            if local.get('accepted'):
                for side in local['sides']:
                    side_ids=set(side['coord_indices'])
                    side['component_membership']=[
                        dict(**ref, members=len(side_ids.intersection(child.get('coord_indices',()))))
                        for child,ref in zip(children,children_refs)
                        if side_ids.intersection(child.get('coord_indices',()))]
    points=np.asarray(base.exterior.coords)@basis+centre
    report.update(status='resolved_projected_support',
                  footprint=dict(points=points.tolist(),area_A2=float(base.area),outer_perimeter_A=float(base.exterior.length),
                                 holes=[(np.asarray(r.coords)@basis+centre).tolist() for r in base.interiors],
                                 normal=axis.tolist(),centre=centre.tolist(),plane='transverse_to_translation',
                                 closed=True,physical_perimeter_resolved=False))
    return report


def resolve_hcp_displacement(cascade):
    """Resolve ambiguous HCP support; never replace local curves with a projected core.

    The axis is measured from the frame's own neutral-pair directions; when they
    do not resolve it the status is 'direction_unresolved' (no external hint).
    """
    result=_resolve(cascade)
    if result is None:cascade.pop('hcp_displacement_resolution',None)
    else:cascade['hcp_displacement_resolution']=result
    stats=cascade.get('loop_stats')
    if stats is not None:
        for key in ('n_resolved_projected_complexes','n_component_contours_in_projected_complexes'):stats.pop(key,None)
        if result is not None:
            resolved=result['status']=='resolved_projected_support'
            stats.update(n_resolved_projected_complexes=int(resolved),n_component_contours_in_projected_complexes=sum(r['associated'] for r in result['component_relations']) if resolved else 0)
    return result
