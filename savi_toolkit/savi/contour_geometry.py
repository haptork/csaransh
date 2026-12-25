"""Numerically stable alpha contours and checks against their source points."""
import numpy as np
import alphashape
from scipy.spatial.distance import pdist
from shapely.geometry import GeometryCollection, MultiPoint, Point, Polygon
from shapely.ops import unary_union
from shapely import distance, points as geometry_points

# Loop-stage contour parameters used by process_xyz for every loop (one definition). The inflation is a
# fixed offset in Angstrom applied to every contour (outward with the sign convention of
# utils.inflate_loop_curve, about +5 A of perimeter), inherited from the loop stage, not derived from the
# lattice.
LOOP_ALPHA = 0.03
LOOP_INFLATION = -0.8


def stable_alpha_shape(points, alpha):
    """Union accepted Delaunay triangles instead of polygonizing unnoded edges.

    Nearly collinear border points can introduce overlapping perimeter edges.
    Polygonizing that linework can lose the entire outer boundary and return
    only a numerical sliver. Unioning the accepted triangles preserves the
    alpha criterion while letting GEOS node the shared linework.
    """
    points = np.unique(np.asarray(points, dtype=float), axis=0)
    if len(points) < 4 or alpha <= 0:
        return MultiPoint(points).convex_hull
    scale = float(np.max(np.ptp(points, axis=0)))
    area_tol = 64 * np.finfo(float).eps * scale**2
    triangles = []
    for indices, radius in alphashape.alphasimplices(points):
        if np.isfinite(radius) and radius < 1.0 / alpha:
            triangle = Polygon(points[indices])
            if triangle.area > area_tol:
                triangles.append(triangle)
    return unary_union(triangles) if triangles else GeometryCollection()


def geometric_boundary_mask(points, alpha):
    """Select a finite component's outline in its fitted 2D plane.

    Graph degree depends on the neighbor radius and lattice direction. It is
    not a reliable surface criterion for HCP prismatic components. Fit the
    representative primitive positions, then use their geometric outline.
    Collinear clouds have no finite loop boundary and are left unselected.
    """
    points = np.asarray(points, dtype=float)
    selected = np.zeros(len(points), dtype=bool)
    info = {'method': 'geometric_alpha_boundary', 'source_lines': len(points)}
    if len(points) < 3 or not np.isfinite(points).all():
        info['reason'] = 'insufficient_or_nonfinite_points'
        return selected, info
    centered = points - points.mean(axis=0)
    _, singular, basis = np.linalg.svd(centered, full_matrices=False)
    if singular[0] == 0 or singular[1] <= singular[0] * 1e-10:
        info['reason'] = 'collinear_primitive_positions'
        return selected, info
    projected = centered @ basis[:2].T
    shape = stable_alpha_shape(projected, alpha if alpha is not None else 0.)
    if shape.is_empty or shape.geom_type not in ('Polygon', 'MultiPolygon'):
        shape = MultiPoint(projected).convex_hull
        info['method'] = 'geometric_convex_boundary'
    tolerance = max(float(np.max(np.ptp(projected, axis=0))) * 1e-9, 1e-12)
    selected = np.asarray(distance(geometry_points(projected), shape.boundary) <= tolerance)
    info.update(selected_lines=int(selected.sum()), projected_area=float(shape.area))
    return selected, info


def component_alpha_shape(boundary_points, component_points, alpha):
    """Repair a grossly incomplete rim hull using the actual component points.

    Applying an alpha filter to a filled component and again to just its rim
    is not idempotent: a large rim has no interior triangles at the original
    length scale. Retry with the original support, retaining the same alpha
    and concavity. Never bridge disconnected regions with a convex hull.
    Callers opt into this repair; cubic reconstruction keeps its old path.
    """
    shape = stable_alpha_shape(boundary_points, alpha)
    source = np.asarray(component_points, dtype=float)
    def largest(geometry):
        if geometry.geom_type == 'Polygon':
            return geometry
        if geometry.geom_type == 'MultiPolygon':
            return max(geometry.geoms, key=lambda p: p.area)
        return None
    polygon = largest(shape)
    before = (contour_consistency(source, np.asarray(polygon.exterior.coords))
              if polygon is not None else {'status': 'warning', 'reasons': ['empty_alpha_geometry']})
    info = dict(reconstructed_from_component=False, before=before)
    if before['status'] == 'ok':
        return shape, info
    candidate = stable_alpha_shape(source, alpha)
    polygon = largest(candidate)
    if polygon is None:
        return shape, dict(info, reason='component_alpha_geometry_unresolved')
    after = contour_consistency(source, np.asarray(polygon.exterior.coords))
    info['after'] = after
    if after['status'] == 'ok' and after['source_coverage'] >= .9:
        return candidate, dict(info, reconstructed_from_component=True,
                               reason='rim_alpha_lost_component_coverage')
    return shape, dict(info, reason='component_alpha_geometry_unresolved')


def contour_consistency(source_points, contour_points, offset=0.0):
    """Report gross disagreement, without rejecting legitimate concave loops.

    Ratios use the convex envelope only as a reference scale, not as the
    desired contour. Thresholds deliberately flag large discrepancies only.
    Coverage allows the requested inflation/deflation offset.
    """
    source = np.asarray(source_points, dtype=float)
    contour = np.asarray(contour_points, dtype=float)
    result = {'status': 'ok', 'reasons': []}
    if (source.ndim != 2 or contour.ndim != 2 or len(source) < 3
            or len(contour) < 3 or not np.isfinite(source).all()
            or not np.isfinite(contour).all()):
        return {'status': 'warning', 'reasons': ['invalid_or_nonfinite_points']}
    reference = MultiPoint(source).convex_hull
    polygon = Polygon(contour)
    # Diameter is attained at convex-envelope vertices; avoid quadratic work
    # over every defect coordinate in a large component.
    source_vertices = np.asarray(reference.exterior.coords) if reference.geom_type == 'Polygon' else source
    contour_envelope = MultiPoint(contour).convex_hull
    contour_vertices = np.asarray(contour_envelope.exterior.coords) if contour_envelope.geom_type == 'Polygon' else contour
    source_diameter = float(pdist(source_vertices).max())
    contour_diameter = float(pdist(contour_vertices).max())
    area_tol = 64 * np.finfo(float).eps * source_diameter**2
    reference_area = float(reference.area)
    result.update(source_area=reference_area, contour_area=float(polygon.area),
                  source_diameter=source_diameter, contour_diameter=contour_diameter,
                  area_ratio=float(polygon.area / reference_area) if reference_area > area_tol else None,
                  diameter_ratio=contour_diameter / source_diameter if source_diameter > 0 else None)
    if not polygon.is_valid:
        result['reasons'].append('invalid_polygon')
    if polygon.area <= area_tol:
        result['reasons'].append('degenerate_area')
    if result['area_ratio'] is not None and result['area_ratio'] < 0.1:
        result['reasons'].append('area_below_tenth_of_source_envelope')
    if result['diameter_ratio'] is not None and result['diameter_ratio'] < 0.5:
        result['reasons'].append('diameter_below_half_of_source')
    allowance = 2 * abs(float(offset)) + 1e-7 * source_diameter
    coverage_polygon = polygon.buffer(allowance)
    coverage = sum(coverage_polygon.covers(Point(point)) for point in source) / len(source)
    result['source_coverage'] = coverage
    if coverage < 0.5:
        result['reasons'].append('fewer_than_half_source_points_covered')
    if source_diameter > 0:
        expansion = 1 + 4 * abs(float(offset)) / source_diameter
        if contour_diameter > 2 * source_diameter * expansion:
            result['reasons'].append('diameter_exceeds_twice_source_scale')
    if result['reasons']:
        result['status'] = 'warning'
    return result
