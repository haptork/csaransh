"""HCP pair-field fallback for records without AnuVikar's native field."""
import numpy as np
from scipy.spatial import cKDTree


def analyze_hcp_partials(cascade):
    """Partial content without the atom frame: recorded displaced pairs only.

    Full-frame measurements (spans, stacking, site field) are made inside
    AnuVikar and assembled by savi.hcp_native_partials. This fallback serves
    records without the native field (cached records, multi-frame input).
    """
    result = dict(basal_parent_winding=dict(status='raw_atoms_unavailable', rims=[]),
                  basal_stacking=dict(status='raw_atoms_unavailable', patches=[]),
                  prismatic_phase_scan=dict(status='raw_atoms_unavailable'),
                  requested=True, structure='hcp', status='field_measurement',
                  source='anuvikar_displaced_pairs', branches=[],
                  partial_branches_extracted=False, partial_content_measured=False)
    cascade['hcp_partial_analysis'] = result
    coords = cascade.get('coords', [])
    box = np.asarray(cascade.get('box'), dtype=float)
    if box.shape != (3,) or not np.all(box > 0):
        result.update(status='unavailable', reason='missing orthogonal box')
        return result
    result['axial_phase_scan'] = dict(status='raw_atoms_unavailable')
    sites, offsets = [], []
    first = 0
    for end in cascade.get('co_defects', []):
        if end-first == 2:
            site, atom = (np.array(coords[i][:3],float) for i in (first,first+1))
            delta = atom-site
            sites.append(site)
            offsets.append(delta-box*np.rint(delta/box))
        first = end
    result.update(recorded_pair_sites=len(sites), interlayer_bonds=0, bonds=[])
    if len(sites)<2:
        return result
    a,c = float(cascade['lat_param']),float(cascade['lat_c'])
    p = np.remainder(sites,box)
    p[p>=box]=0.
    pairs = cKDTree(p,boxsize=box).query_pairs(np.hypot(a/np.sqrt(3),c/2)*1.03,output_type='ndarray')
    # Neighbour test is on ideal site coordinates; the tolerance accommodates
    # printed coordinates and homogeneous cell strain, not displacement size.
    vec = p[pairs[:,1]]-p[pairs[:,0]]
    vec -= box*np.rint(vec/box)
    use = (abs(abs(vec[:,2])-c/2)<.03*c) & (abs(np.linalg.norm(vec[:,:2],axis=1)-a/np.sqrt(3))<.03*a)
    pairs,vec = pairs[use],vec[use]
    offsets = np.asarray(offsets)
    for (i,j),v in zip(pairs,vec):
        if v[2]<0:
            i,j=j,i
            v=-v
        jump=offsets[j]-offsets[i]
        result['bonds'].append(dict(lower_site=p[i].tolist(), upper_site=p[j].tolist(),
                                    jump=jump.tolist(), midpoint=((p[i]+v/2)%box).tolist()))
    result['interlayer_bonds']=len(pairs)
    return result
