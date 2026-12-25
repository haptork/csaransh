"""Mesoscopic HCP support graph from actual surviving dumbbell triads.

This experimental analysis reports local support, not Burgers circuits or a
physical dislocation line. It never changes the input cascade or raw contours.
"""
import numpy as np
from scipy.spatial import cKDTree


def _id(value):
    try:
        number = float(value)
        if np.isfinite(number) and number == int(number):
            return str(int(number))
    except (ValueError, TypeError, OverflowError):
        pass
    return str(value)


def _minimum_image(delta, box):
    result = np.asarray(delta, dtype=float).copy()
    good = box > 0
    result[..., good] -= box[good] * np.rint(result[..., good] / box[good])
    return result


def extract_hcp_displacement_pairs(cascade, *, min_displacement_in_a=1e-10):
    """Decode signed, site-local pairs from SAVI's half-open site groups.

    A surviving pair joins the first non-surviving atom to each surviving
    atom in the same valid multi-occupant group. A neutral threshold dyad is
    emitted only for an exactly two-record non-surviving vacancy/atom group.
    Standalone vacancies, neutral multi-occupant groups, and malformed groups
    are never turned into displacement pairs. Endpoint coordinates are
    unwrapped relative to the actual site, on periodic axes only.
    """
    if str(cascade.get('structure','')).lower() != 'hcp':
        return None
    a=float(cascade.get('lat_param',0)); box=np.asarray(cascade.get('box',[]),float)
    if (not np.isfinite(a) or a<=0 or box.shape!=(3,) or
        not np.isfinite(box).all() or np.any(box<0) or
        not np.isfinite(min_displacement_in_a) or min_displacement_in_a<0):
        raise ValueError('finite positive lattice parameter and nonnegative box/threshold required')
    coords=cascade.get('coords',[]); ends=cascade.get('co_defects',[])
    records=[]; rejected=[]; first=0
    for raw_end in ends:
        if (not isinstance(raw_end,(int,np.integer)) or isinstance(raw_end,(bool,np.bool_))
            or raw_end<=first or raw_end>len(coords)):
            raise ValueError('co_defects must contain strictly increasing exclusive coordinate ends')
        end=int(raw_end); group=coords[first:end]
        valid=True
        for row in group:
            try:
                valid = valid and len(row)>=6 and row[3] in (0,1) and row[5] in (0,1) and np.isfinite(np.asarray(row[:3],float)).all()
            except (TypeError,ValueError):
                valid=False
        if not valid or group[0][3]!=0 or (len(group)>1 and (group[0][5] or group[1][3]!=1 or group[1][5] or any(row[3]!=1 for row in group[1:]))):
            rejected.append(dict(start=first,end=end,reason='malformed_site_group'))
            first=end;continue
        if len(group)==1:
            first=end;continue
        site=np.asarray(group[0][:3],float)
        baseline=site+_minimum_image(np.asarray(group[1][:3],float)-site,box)
        roles = [('neutral_threshold',first+1,site,baseline)] if len(group)==2 else []
        if len(group)>2:
            for i in range(first+2,end):
                if coords[i][5]:
                    target=site+_minimum_image(np.asarray(coords[i][:3],float)-site,box)
                    # Unwrap target relative to the baseline to preserve its
                    # physically shortest signed pair across a periodic face.
                    target=baseline+_minimum_image(target-baseline,box)
                    roles.append(('surviving_dumbbell',i,baseline,target))
        for role,index,start,stop in roles:
            delta=stop-start;length=float(np.linalg.norm(delta))
            if length <= min_displacement_in_a*a:
                rejected.append(dict(start=first,end=end,coord_index=index,reason='degenerate_pair'))
                continue
            records.append(dict(role=role, coord_index=index, cluster=_id(coords[index][4]),
                site_index=first, baseline_index=first if role=='neutral_threshold' else first+1,
                group_span=[first,end], site_position=site.tolist(),
                endpoint_start=start.tolist(), endpoint_end=stop.tolist(),
                displacement=delta.tolist(), displacement_length=length, axis=(delta/length).tolist()))
        first=end
    valid_sia={r['coord_index'] for r in records if r['role']=='surviving_dumbbell'}
    def surviving(row, point_type):
        try:
            return len(row)>5 and row[3]==point_type and row[5] == 1
        except (TypeError, ValueError):
            return False
    surviving_sia=[i for i,r in enumerate(coords) if surviving(r,1)]
    surviving_v=[i for i,r in enumerate(coords) if surviving(r,0)]
    return dict(version='hcp_displacement_pairs_v1', pairs=records, rejected_groups=rejected,
        uncovered_sia_indices=sorted(set(surviving_sia)-valid_sia), vacancy_indices=surviving_v,
        periodic_axes=(box>0).tolist(), min_displacement_in_a=float(min_displacement_in_a))


def build_hcp_domain_graph(cascade, *, contact_in_a=1.5, axis_tolerance_deg=25., face_tolerance_deg=25.):
    """Build contact-compatible domains from saved ``coords``/``co_defects``.

    Unit i is a surviving SIA in a three-record co-defect triad; its direction
    is the minimum-image displacement from record i-1 to i. Nodes and edges
    refer to original coord indices. Candidate triangular faces require three
    measured contact edges, nonzero area and coherent pair axes. Coplanar
    adjacent triangles form patches; boundaries are returned only when every
    boundary vertex has degree two. These are graph boundaries, not fitted
    dislocation contours. Vacancies and incomplete/degenerate triads remain
    explicitly uncovered. Thresholds are geometric conventions.
    """
    if str(cascade.get('structure', '')).lower() != 'hcp':
        return None
    a = float(cascade.get('lat_param', 0)); box = np.asarray(cascade.get('box', []), float)
    if not np.isfinite(a) or a <= 0 or box.shape != (3,) or not np.isfinite(box).all():
        raise ValueError('finite HCP lattice parameter and box required')
    if not (np.isfinite(contact_in_a) and contact_in_a > 0 and
            0 <= axis_tolerance_deg < 90 and 0 <= face_tolerance_deg < 90):
        raise ValueError('invalid contact or angle threshold')
    coords = cascade.get('coords', [])
    decoded = extract_hcp_displacement_pairs(cascade, min_displacement_in_a=.1)
    units = [dict(coord_index=r['coord_index'], cluster=r['cluster'],
                  triad_indices=[r['site_index'],r['baseline_index'],r['coord_index']],
                  group_span=r['group_span'], position=list(map(float,coords[r['coord_index']][:3])),
                  displacement=r['displacement'], axis=r['axis'], displacement_length=r['displacement_length'])
             for r in decoded['pairs'] if r['role']=='surviving_dumbbell']
    edges = []; components = []; patches = []
    for cluster in sorted({u['cluster'] for u in units}):
        if cluster == '-1':
            components.extend(dict(cluster=cluster, coord_indices=[u['coord_index']], contact_edges=0)
                              for u in units if u['cluster']==cluster)
            continue
        group = [u for u in units if u['cluster']==cluster]
        p = np.asarray([u['position'] for u in group]); axes = np.asarray([u['axis'] for u in group])
        if len(group) < 2:
            pairs = []
        elif np.any(box > 0):
            wrapped=p.copy(); periodic=box>0; wrapped[:,periodic] %= box[periodic]
            pairs = sorted(cKDTree(wrapped,boxsize=box).query_pairs(contact_in_a*a))
        else:
            pairs = sorted(cKDTree(p).query_pairs(contact_in_a*a))
        adjacency = [set() for _ in group]; local_edges = []
        cosine = np.cos(np.deg2rad(axis_tolerance_deg))
        for i,j in pairs:
            similarity = abs(float(axes[i] @ axes[j]))
            if similarity + 1e-12 < cosine:
                continue
            delta = _minimum_image(p[j]-p[i],box)
            adjacency[i].add(j); adjacency[j].add(i); local_edges.append((i,j))
            edges.append(dict(cluster=cluster, coord_indices=[group[i]['coord_index'],group[j]['coord_index']],
                distance=float(np.linalg.norm(delta)), axis_angle_deg=float(np.degrees(np.arccos(np.clip(similarity,0,1)))),
                periodic_displacement=delta.tolist()))
        unseen=set(range(len(group)))
        while unseen:
            stack=[min(unseen)]; unseen.remove(stack[0]); region=[]
            while stack:
                i=stack.pop(); region.append(i)
                for j in sorted(adjacency[i] & unseen):
                    unseen.remove(j); stack.append(j)
            region_set=set(region)
            components.append(dict(cluster=cluster, coord_indices=sorted(group[i]['coord_index'] for i in region),
                                   contact_edges=sum(i in region_set and j in region_set for i,j in local_edges)))
        triangles=[]
        for i in range(len(group)):
            for j in sorted(k for k in adjacency[i] if k>i):
                for k in sorted(adjacency[i] & adjacency[j]):
                    if k<=j: continue
                    v=_minimum_image(p[j]-p[i],box); w=_minimum_image(p[k]-p[i],box)
                    normal=np.cross(v,w); magnitude=float(np.linalg.norm(normal))
                    if magnitude <= .1*a*a: continue
                    triangles.append((tuple(sorted((i,j,k))),normal/magnitude))
        # Connect triangles only through a common edge with compatible planes.
        face_adj=[set() for _ in triangles]; edge_faces={}
        for i,(nodes,_) in enumerate(triangles):
            for e in ((nodes[0],nodes[1]),(nodes[0],nodes[2]),(nodes[1],nodes[2])):
                edge_faces.setdefault(e,[]).append(i)
        threshold=np.cos(np.deg2rad(face_tolerance_deg))
        for ids in edge_faces.values():
            for q,i in enumerate(ids):
                for j in ids[q+1:]:
                    if abs(float(triangles[i][1]@triangles[j][1]))+1e-12 >= threshold:
                        face_adj[i].add(j);face_adj[j].add(i)
        unseen=set(range(len(triangles)))
        while unseen:
            stack=[min(unseen)]; unseen.remove(stack[0]); patch=[]
            while stack:
                i=stack.pop();patch.append(i)
                for j in sorted(face_adj[i] & unseen):
                    unseen.remove(j);stack.append(j)
            if len(patch)<2:continue
            counts={}
            for t in patch:
                nodes=triangles[t][0]
                for e in ((nodes[0],nodes[1]),(nodes[0],nodes[2]),(nodes[1],nodes[2])):counts[e]=counts.get(e,0)+1
            boundary=[e for e,count in counts.items() if count==1]; degrees={}
            for i,j in boundary:degrees[i]=degrees.get(i,0)+1;degrees[j]=degrees.get(j,0)+1
            closed=bool(boundary) and all(degree==2 for degree in degrees.values()) and all(c<=2 for c in counts.values())
            to_id=lambda i: group[i]['coord_index']
            patches.append(dict(cluster=cluster, triangles=[[to_id(i) for i in triangles[t][0]] for t in patch],
                boundary_edges=[[to_id(i),to_id(j)] for i,j in sorted(boundary)] if closed else None,
                boundary_status='closed_graph_boundary' if closed else 'unresolved',
                interpretation='local contact triangles; not a physical dislocation surface'))
    loops = cascade.get('loops', {})
    for component in components:
        members=set(component['coord_indices']); mapped=[]
        for key, records in loops.items():
            if _id(key) != component['cluster']: continue
            for ordinal, loop in enumerate(records):
                if loop.get('loop_type') == 'vacancy': continue
                overlap=len(members & set(loop.get('coord_indices', [])))
                if overlap:
                    mapped.append(dict(loop_index=int(loop.get('loop_index') if loop.get('loop_index') is not None else ordinal),
                                       overlapping_members=overlap))
        component['source_loop_overlaps']=sorted(mapped, key=lambda x:x['loop_index'])
    return dict(version='hcp_domain_graph_v1', units=units, edges=edges, components=components, patches=patches,
        uncovered_sia_indices=decoded['uncovered_sia_indices'], vacancy_indices=decoded['vacancy_indices'],
        rejected_groups=decoded['rejected_groups'],
        policy=dict(contact_in_a=float(contact_in_a), axis_tolerance_deg=float(axis_tolerance_deg),
                    face_tolerance_deg=float(face_tolerance_deg)),
        interpretation='Local displacement-compatible support; no physical branch or loop count inferred')
