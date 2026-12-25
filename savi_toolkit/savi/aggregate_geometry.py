"""Geometry of surviving defect aggregates, independent of dislocation labels."""
import numpy as np
from scipy.spatial import ConvexHull
from .contour_geometry import stable_alpha_shape


def aggregate_envelopes(cascade, alpha=.03):
    """Return explicit aggregate geometry; none of these objects is a loop claim.

    Planarity is reported as a continuous ratio. A 2D projection is always
    labelled as such; a closed convex polyhedron is additionally emitted for
    nonplanar point sets. All contributing coordinate indices remain explicit.
    """
    from .interface import _minimum_span_unwrap
    coords=cascade.get('coords',[])
    groups={}
    for i,row in enumerate(coords):
        if len(row)>5 and row[3]==1 and row[5] and row[4]>0:
            groups.setdefault(str(row[4]),[]).append(i)
    out=[]
    for cid,indices in groups.items():
        p=np.array([coords[i][:3] for i in indices],float)
        if len(p)<3 or not np.isfinite(p).all():continue
        original=p.copy()
        p=_minimum_span_unwrap(p,cascade.get('box',[0,0,0]))
        shifted=bool(np.any(abs(p-original)>1e-8))
        centre=p.mean(axis=0);q=p-centre
        _,s,axes=np.linalg.svd(q,full_matrices=False)
        if s[0]<=0 or s[1]<s[0]*1e-10:continue
        # Canonicalize signs to keep review projections stable.
        for axis in axes:
            if axis[np.argmax(abs(axis))]<0:axis*=-1
        projected=q@axes[:2].T
        shape=stable_alpha_shape(projected,alpha)
        parts=[] if shape.is_empty else list(shape.geoms) if shape.geom_type=='MultiPolygon' else [shape]
        parts=[part for part in parts if part.geom_type=='Polygon' and part.area>0]
        ratio=float(s[2]/s[1]) if len(s)>2 else 0.
        record=dict(cluster=cid,coord_indices=indices,members=len(indices),
                    kind='surviving_interstitial_aggregate',is_dislocation_loop=False,
                    periodic_image_shifted=shifted,
                    burgers_vector=None,burgers_status='unresolved_by_geometry',
                    centre=centre.tolist(),projection_axes=axes[:2].tolist(),
                    normal=axes[2].tolist(),nonplanarity=ratio,
                    projected_envelopes=[dict(points=(np.array(part.exterior.coords)@axes[:2]+centre).tolist(),
                                              area=float(part.area),length=float(part.exterior.length))
                                         for part in parts])
        if len(p)>=4 and s[2]>s[0]*1e-8:
            hull=ConvexHull(p)
            record['hull_3d']=dict(points=p.tolist(),triangles=hull.simplices.tolist(),
                                   volume=float(hull.volume),area=float(hull.area))
        out.append(record)
    return out


def add_aggregate_traces(fig,envelopes):
    """Add explicitly geometric review layers to an existing 3D Plotly figure."""
    import plotly.graph_objects as go
    for e in envelopes or []:
        label=f"Aggregate {e['cluster']} (B unresolved; not a loop)"
        for i,part in enumerate(e['projected_envelopes']):
            p=np.asarray(part['points'])
            fig.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='lines',
                line=dict(color='#c58a34',width=4,dash='dash'),name=label+' · projection',
                legendgroup='aggregate-'+e['cluster'],showlegend=i==0,
                hovertemplate=f"{e['members']} surviving SIAs<br>Projected geometry only<br>Non-planarity {e['nonplanarity']:.3f}<extra></extra>"))
        if 'hull_3d' in e:
            h=e['hull_3d'];p=np.asarray(h['points']);t=np.asarray(h['triangles'])
            fig.add_trace(go.Mesh3d(x=p[:,0],y=p[:,1],z=p[:,2],i=t[:,0],j=t[:,1],k=t[:,2],
                color='#72b8d1',opacity=.1,name=label+' · 3D hull',showlegend=True,
                legendgroup='aggregate-'+e['cluster'],
                hovertemplate="Geometric aggregate hull<br>No Burgers-vector assignment<extra></extra>"))
    return fig
