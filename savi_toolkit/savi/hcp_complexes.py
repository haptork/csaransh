"""HCP component support and descriptive composite morphology.

This is an interpretation layer, not a partial/dislocation branch extractor.
It leaves raw contours, populations, membership, legacy significance and SAMUH
symbols intact. Context-view significance is separate and explicitly exported.
Thresholds are geometric/support conventions, not physical ground truth.
"""
import numpy as np
from scipy.spatial import cKDTree


def _cluster_id(value):
    try:
        number = float(value)
        if np.isfinite(number) and number == int(number):
            return str(int(number))
    except (ValueError, TypeError, OverflowError):
        pass
    return str(value)


def unwrap(p,L):
    p=p.copy()
    for j,length in enumerate(L):
        if length<=0 or len(p)<2:continue
        v=np.sort(p[:,j]%length);gaps=np.diff(np.r_[v,v[0]+length]);start=v[(int(gaps.argmax())+1)%len(v)]
        moved=(p[:,j]-start)%length+start
        if np.ptp(moved)<np.ptp(p[:,j])-1e-8:p[:,j]=moved
    return p


def geometry(p):
    centre=p.mean(0);_,s,axes=np.linalg.svd(p-centre,full_matrices=False)
    ratio=float(s[2]/s[1]) if len(s)>2 and s[1]>1e-10 else 0.
    normal=axes[-1] if len(s)>2 and s[1]>1e-10 else None
    return centre,s,normal,ratio


def describe_hcp_components(cascade,*,annotate=False):
    if str(cascade.get('structure','')).lower()!='hcp':return []
    coords=cascade.get('coords',[]);loops=cascade.get('loops',{});L=np.array(cascade.get('box',[0,0,0]),float);a=float(cascade.get('lat_param',0))
    if L.shape!=(3,) or not np.isfinite(L).all() or not np.isfinite(a) or a<=0:return []
    summaries=[]
    for cid,items in loops.items():
        for point_type in [1,0]:
            population=[i for i,row in enumerate(coords) if len(row)>5 and row[5] and row[3]==point_type and _cluster_id(row[4])==_cluster_id(cid)]
            relevant=[loop for loop in items if (loop.get('loop_type')=='vacancy')==(point_type==0)]
            if not population or not relevant:continue
            allp=unwrap(np.array([coords[i][:3] for i in population],float),L);lookup={index:k for k,index in enumerate(population)}
            centre,s,_,nonplanarity=geometry(allp);radius=np.linalg.norm(allp-centre,axis=1);median=float(np.median(radius));central_fraction=float(np.mean(radius<.5*median)) if median>1e-10 else 1.
            domains=[];owned=set();duplicates=set()
            for ordinal,loop in enumerate(relevant):
                members=set(loop.get('coord_indices',[]))&set(population);duplicates|=owned&members;owned|=members
                p=allp[[lookup[i] for i in sorted(members)]]
                normal=None;ratio=0.;domain_centre=None;rms=None
                if len(p)>=3:
                    domain_centre,ds,normal,ratio=geometry(p);rms=float(ds[-1]/np.sqrt(len(p))) if len(ds)==3 else None
                domains.append(dict(loop=loop,key=int(loop.get('loop_index',ordinal) if loop.get('loop_index') is not None else ordinal),members=members,points=p,normal=normal,nonplanarity=ratio,centre=domain_centre,rms=rms))
            N=len(population);maximum=max(map(lambda d:len(d['members']),domains));residual=(N-len(owned))/N
            substantial=[d for d in domains if len(d['members'])>=max(6.,.2*maximum)]
            normals=np.array([d['normal'] for d in substantial if d['normal'] is not None and d['nonplanarity']<=.35])
            diversity=float(np.linalg.eigvalsh(normals.T@normals/len(normals))[-2]) if len(normals)>1 else 0.
            # Edges represent measured proximity in 3D, not projected crossings.
            contacts=[];groups=[{i} for i in range(len(substantial))]
            for i,left in enumerate(substantial):
                for j in range(i+1,len(substantial)):
                    right=substantial[j];distance=float(cKDTree(left['points']).query(right['points'])[0].min())
                    if distance<=1.5*a:
                        contacts.append(sorted([left['key'],right['key']]));ga=next(g for g in groups if i in g);gb=next(g for g in groups if j in g)
                        if ga is not gb:ga.update(gb);groups.remove(gb)
            sides=[sorted(substantial[i]['key'] for i in group) for group in groups]
            kind='coherent_component' if len(domains)==1 else 'adjacent_components'
            complex_context=(N>=12 and nonplanarity>=.25 and residual>=.35)
            if complex_context:
                kind='residual_rich_complex'
                if 2<=len(substantial)<=5 and len(groups)==2:
                    first,second=groups;pa=np.vstack([substantial[i]['points'] for i in first]);pb=np.vstack([substantial[i]['points'] for i in second]);ca,_,na,_=geometry(pa);cb,_,nb,_=geometry(pb)
                    angle=float(np.degrees(np.arccos(np.clip(abs(na@nb),0,1)))) if na is not None and nb is not None else 90.
                    if angle<=45. and np.linalg.norm(ca-cb)>=2*a and min(len(pa),len(pb))>=.1*N:kind='split_side_support'
                elif len(substantial)>=4 and len(normals)>=3 and nonplanarity>=.35 and central_fraction<=.05 and diversity>=.1:
                    kind='cage_like_3d_support'
            if len(domains)==2 and all(d['normal'] is not None and d['rms'] is not None and d['rms']<.2*a for d in domains):
                one,two=domains;angle=float(np.degrees(np.arccos(np.clip(abs(one['normal']@two['normal']),0,1))))
                separation=abs(float((one['centre']-two['centre'])@one['normal']))
                balance=min(len(one['members']),len(two['members']))/max(len(one['members']),len(two['members']))
                if angle<10. and separation>1.5*a and balance>=.5:kind='paired_parallel_support_sheets'
            borderline=(len(domains)==1 and maximum<=8 and N<=12)
            if borderline:kind='borderline_small_bundle'
            complex_kind=kind in ['residual_rich_complex','cage_like_3d_support','split_side_support']
            records=[]
            for d in domains:
                loop=d['loop'];count=len(d['members']);raw=bool(loop.get('raw_is_significant',loop.get('is_significant',True)))
                tiny=(count<max(6.,.2*maximum) and count<.1*N)
                weak=(count<4) or (complex_kind and (tiny or (kind=='residual_rich_complex' and count<=8 and count<.25*N)))
                # HD-003 (switch only): a tube wall attached to a partial loop is counted with that loop, not on its own
                wall=(loop.get('composite_child') or {}).get('role')=='tube_wall'
                tier='attached_tube_wall' if wall else 'weak_local_support' if weak else 'borderline_small_bundle' if borderline else 'substantial_component_support'
                records.append(dict(loop_index=d['key'],source_member_count=count,reported_component_size=loop.get('component_size'),support_fraction=count/N,relative_to_largest=count/max(maximum,1),tier=tier,raw_is_significant=raw,context_is_significant=raw and not weak and not wall))
                if annotate and (complex_kind or borderline or kind=='paired_parallel_support_sheets' or wall):
                    loop.update(context_is_significant=raw and not weak and not wall,source_member_count=count,
                        complex_topology=kind,significance_diagnostics=dict(policy='hcp_context_v1',tier=tier,actual_surviving_members=count,
                        cluster_surviving_members=N,relative_to_largest=count/max(maximum,1),residual_support_fraction=residual,
                        interpretation='Descriptive support confidence; no physical loop/partial ground truth'))
                    loop['support_role']='small_bundle_contour' if borderline else 'local_component_boundary'
            if kind!='coherent_component':
                summaries.append(dict(cluster=_cluster_id(cid),point_type='sia' if point_type else 'vacancy',topology=kind,
                    object_scope='point_defect_cluster',physical_loop_count=None,partial_branches_extracted=False,
                    raw_contours=len(domains),raw_significant_contours=sum(r['raw_is_significant'] for r in records),context_significant_contours=sum(r['context_is_significant'] for r in records),
                    surviving_members=N,contour_supported_members=len(owned),residual_members=N-len(owned),shared_members=len(duplicates),
                    nonplanarity=nonplanarity,central_fraction=central_fraction,plane_normal_diversity=diversity,
                    side_groups=sorted(sides),contacts=sorted(contacts),components=sorted(records,key=lambda r:r['loop_index']),
                    significance_sensitivity={str(t):sum(r['source_member_count']>=t and r['raw_is_significant'] for r in records) for t in [4,6,8]},
                    policy=dict(version='hcp_context_v1',extraction_minimum_unchanged=True,
                        context_small_members=6,small_relative_to_largest=.2,small_fraction_of_cluster=.1,
                        residual_rich_small_members=8,residual_rich_support_fraction=.25,
                        borderline_bundle_members=8),
                    interpretation='Geometry/support description; component count is not a physical dislocation count'))
    return sorted(summaries,key=lambda x:(x['cluster'],x['point_type']))


def annotate_hcp_components(cascade):
    """Attach context metadata, preserving extraction and raw coordinate labels."""
    if str(cascade.get('structure','')).lower()!='hcp':return None
    for group in cascade.get('loops',{}).values():
        for loop in group:
            if loop.get('significance_diagnostics',{}).get('policy')=='hcp_context_v1':
                for key in ['context_is_significant','source_member_count','complex_topology','significance_diagnostics','support_role']:
                    loop.pop(key,None)
    summaries=describe_hcp_components(cascade,annotate=True)
    if not summaries:
        cascade.pop('hcp_complexes',None);cascade.pop('hcp_point_support',None)
        return []
    points={};coords=cascade.get('coords',[])
    for cid,group in cascade.get('loops',{}).items():
        for loop in group:
            if 'context_is_significant' not in loop:continue
            point_type=0 if loop.get('loop_type')=='vacancy' else 1
            for index in loop.get('coord_indices',[]):
                if not 0<=index<len(coords):continue
                row=coords[index]
                if len(row)<6 or not row[5] or row[3]!=point_type or _cluster_id(row[4])!=_cluster_id(cid):continue
                record=points.setdefault(int(index),dict(context_is_significant=False,tiers=[]))
                record['context_is_significant'] |= bool(loop['context_is_significant'])
                tier=loop['significance_diagnostics']['tier']
                if tier not in record['tiers']:record['tiers'].append(tier)
    cascade['hcp_complexes']=summaries;cascade['hcp_point_support']=points
    return summaries
