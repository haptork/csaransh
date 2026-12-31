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


# Row-closed contour, both lengths in units of the row width (square root of the plane area one row owns).
# Chosen on ideal row lattices alone (discs, ellipses, squares, notched squares of 12 to 200 rows): smallest
# perimeter error on the convex shapes that still follows a notch three rows wide to within 10 %.
ROW_SMOOTHING = 0.6
ROW_VERTEX_STEP = 1.3


def distinct_rows(points, row_area):
    """Mean position of each occupied row; pieces of one row closer than half a row width count once."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    points = np.asarray(points, dtype=float)
    pairs = cKDTree(points).query_pairs(0.5 * np.sqrt(row_area), output_type='ndarray')
    n = len(points)
    count, label = connected_components(
        coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)
    return np.stack([np.bincount(label, points[:, k]) for k in (0, 1)], axis=1) / np.bincount(label)[:, None]


def row_closed_contour(points, row_area):
    """Outline whose area is the number of rows times the plane area of one row.

    ``points`` (n, 2) are the rows of one loop where they cross its plane. Every row gains or loses one
    atom, so n rows stand for the area n * row_area = n * Omega / |b.n|. The rows are smoothed by a
    Gaussian narrower than a row width and the level is set by that area. No length in Angstrom enters, and a
    concave rim stays concave. Returns (closed vertices, area, info) or None for fewer than three rows.
    """
    import contourpy
    points = np.asarray(points, dtype=float)
    if len(points) < 3 or not np.isfinite(points).all() or not row_area > 0:
        return None
    unit = float(np.sqrt(row_area))
    origin = points.mean(axis=0)
    rows = distinct_rows((points - origin) / unit, 1.0)
    if len(rows) < 3:
        return None

    def ring_area(ring):
        return 0.5 * float(np.sum(ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1]))

    # Rows of one component can stand further apart than nearest neighbours (HCP): widen the smoothing
    # until one ring holds them.
    for width in ROW_SMOOTHING * np.array([1.0, 1.25, 1.5, 2.0, 2.5]):
        step = width / 2.5
        x, y = (np.arange(rows[:, k].min() - 5 * width, rows[:, k].max() + 5 * width + step, step) for k in (0, 1))
        gx = np.exp(-(x[:, None] - rows[:, 0]) ** 2 / (2 * width ** 2))
        gy = np.exp(-(y[:, None] - rows[:, 1]) ** 2 / (2 * width ** 2))
        field = gy @ gx.T / (2 * np.pi * width ** 2)
        contours = contourpy.contour_generator(x, y, field)
        low, high = 0.0, float(field.max())
        for _ in range(24):
            level = 0.5 * (low + high)
            if abs(sum(ring_area(r) for r in contours.lines(level))) > len(rows):
                low = level
            else:
                high = level
        rings = sorted(contours.lines(low), key=lambda r: -abs(ring_area(r)))
        if not rings:  # the rows stand closer than one row area each: no outline can hold that area
            return None
        outer = Polygon(rings[0])
        separate = [r for r in rings[1:] if not outer.contains(Point(r[0]))]
        if not separate:
            break
    ring = rings[0]
    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    count = max(6, int(round(along[-1] / ROW_VERTEX_STEP)))
    at = np.arange(count) * along[-1] / count
    vertices = np.stack([np.interp(at, along, ring[:, k]) for k in (0, 1)], axis=1)
    vertices = np.r_[vertices, vertices[:1]]
    centre = vertices[:-1].mean(axis=0)
    vertices = centre + (vertices - centre) * np.sqrt(abs(ring_area(ring)) / abs(ring_area(vertices)))
    if not Polygon(vertices).is_valid:
        vertices = ring
    info = dict(rows=len(rows), sources=len(points), row_area=float(row_area), smoothing=float(width),
                pieces=1 + len(separate), holes=len(rings) - 1 - len(separate))
    return origin + unit * vertices, abs(ring_area(vertices)) * row_area, info


def one_image(points, box):
    """A path in one periodic image: each vertex next to the one before it."""
    P = np.asarray(points, float)
    box = np.zeros(3) if box is None else np.asarray(box, float).ravel()[:3]
    if P.ndim != 2 or len(P) < 2 or not np.any(box > 0):
        return P
    step = np.diff(P, axis=0)
    step -= np.where(box > 0, box, 0) * np.rint(step / np.where(box > 0, box, np.inf))
    return np.vstack([P[:1], P[0] + np.cumsum(step, axis=0)])


def enclosed_area(points, normal=(0.0, 0.0, 1.0)):
    """Area enclosed by a closed planar curve in three dimensions."""
    points = np.asarray(points, dtype=float)
    points = points - points.mean(axis=0)
    normal = np.asarray(normal, dtype=float)
    total = np.cross(points, np.roll(points, -1, axis=0)).sum(axis=0)
    return 0.5 * abs(float(total @ normal)) / float(np.linalg.norm(normal))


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
