"""HCP habit planes: the matcher compares a fitted normal with the true normals of every plane of each family.

A plane (h k i l) has the normal h b1 + k b2 + l b3 of the reciprocal lattice, which depends on c/a, and a family
has up to six planes. A loop on any of them must match its family at 0 degrees, whichever way the box is turned.
"""
import math

import numpy as np
import pytest

from savi.habit_plane import (
    calculate_habit_plane,
    generate_equivalent_normals,
    hcp_plane_normal,
    hcp_plane_variants,
    match_to_crystallographic_plane,
)

IDEAL = math.sqrt(8.0 / 3.0)
FAMILIES = {
    '{0001}': ((0, 0, 0, 1), 1),
    '{10-10}': ((1, 0, -1, 0), 3),
    '{11-20}': ((1, 1, -2, 0), 3),
    '{10-11}': ((1, 0, -1, 1), 6),
    '{10-12}': ((1, 0, -1, 2), 6),
    '{11-23}': ((1, 1, -2, 3), 6),
    '{11-22}': ((1, 1, -2, 2), 6),
}


def _direction(uvtw, c_over_a):
    """Cartesian vector of the lattice direction [u v t w]; x along a1, z along c (a = 1)."""
    u, v, t, w = uvtw
    a1, a2, a3 = np.array([1.0, 0, 0]), np.array([-0.5, math.sqrt(3) / 2, 0]), np.array([-0.5, -math.sqrt(3) / 2, 0])
    return u * a1 + v * a2 + t * a3 + w * np.array([0, 0, c_over_a])


@pytest.mark.parametrize('family', sorted(FAMILIES))
def test_every_plane_of_a_family_is_listed_once(family):
    indices, count = FAMILIES[family]
    variants = hcp_plane_variants(indices)
    assert len(variants) == count
    normals = np.array([hcp_plane_normal(v, IDEAL) for v in variants])
    # distinct planes: no two normals parallel
    gram = np.abs(normals @ normals.T) - np.eye(count)
    assert gram.max() < 0.999
    assert all(v[0] + v[1] + v[2] == 0 for v in variants)


@pytest.mark.parametrize('c_over_a', [IDEAL, 1.593, 1.856])
def test_plane_normal_is_perpendicular_to_the_directions_in_the_plane(c_over_a):
    # zone law in four indices: [u v t w] lies in (h k i l) when hu + kv + it + lw = 0
    cases = {
        (0, 0, 0, 1): [(2, -1, -1, 0), (1, 0, -1, 0)],
        (1, 0, -1, 0): [(0, 0, 0, 1), (-1, 2, -1, 0)],
        (1, 1, -2, 0): [(0, 0, 0, 1), (1, -1, 0, 0)],
        (1, 0, -1, 1): [(-1, 2, -1, 0), (-1, 0, 1, 2)],
        (1, 1, -2, 2): [(1, -1, 0, 0), (-1, -1, 2, 3)],
    }
    for plane, directions in cases.items():
        n = hcp_plane_normal(plane, c_over_a)
        for d in directions:
            assert sum(p * q for p, q in zip(plane, d)) == 0
            v = _direction(d, c_over_a)
            assert abs(n @ v) / np.linalg.norm(v) < 1e-12


@pytest.mark.parametrize('family', sorted(FAMILIES))
@pytest.mark.parametrize('c_over_a', [IDEAL, 1.593])
def test_a_normal_on_any_plane_of_a_family_matches_that_family(family, c_over_a):
    indices, _ = FAMILIES[family]
    for variant in hcp_plane_variants(indices):
        n = hcp_plane_normal(variant, c_over_a)
        for sign in (1.0, -1.0):
            best, confidence, angle = match_to_crystallographic_plane(sign * n, 'hcp', c_over_a=c_over_a)
            assert best['family'] == family
            assert best['specific_indices'] == variant
            assert best['indices'] == indices          # the family representative stays the stored index
            assert angle < 1e-4 and confidence == 'high'


def test_pure_edge_a_loop_is_named_second_order_prism_not_first():
    # normal along a = 1/3<11-20>: the plane is {11-20}. The first-order prism {10-10} is 30 degrees away.
    for angle in (0.0, 60.0, 120.0):
        n = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle)), 0.0])
        best, confidence, dev = match_to_crystallographic_plane(n, 'hcp')
        assert best['family'] == '{11-20}' and confidence == 'high'
    for angle in (30.0, 90.0, 150.0):
        n = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle)), 0.0])
        assert match_to_crystallographic_plane(n, 'hcp')[0]['family'] == '{10-10}'


def test_every_direction_is_within_thirty_degrees_of_a_listed_plane():
    # the fitted plane is accepted for drawing when it is within 30 degrees of a listed plane: in HCP, as in
    # BCC and FCC, that holds for every direction, so the choice of drawing plane never depends on which way
    # a loop is turned in the box
    rng = np.random.default_rng(7)
    x = rng.normal(size=(4000, 3))
    x /= np.linalg.norm(x, axis=1)[:, None]
    worst = max(match_to_crystallographic_plane(v, 'hcp')[2] for v in x)
    assert worst < 25.0


def test_cubic_matching_is_unchanged():
    assert len(generate_equivalent_normals((1, 1, 0), 'bcc')) == 12
    assert len(generate_equivalent_normals((1, 1, 1), 'fcc')) == 8
    assert len(generate_equivalent_normals((1, 0, 0), 'bcc')) == 6
    best, confidence, dev = match_to_crystallographic_plane(np.array([1.0, 1.0, 0.0]) / math.sqrt(2), 'bcc')
    assert best['family'] == '{110}' and confidence == 'high' and dev < 1e-4
    best, confidence, dev = match_to_crystallographic_plane(np.array([1.0, 1.0, 1.0]) / math.sqrt(3), 'fcc')
    assert best['family'] == '{111}' and confidence == 'high'
    # the c/a argument is ignored for cubic structures
    assert match_to_crystallographic_plane(np.array([1.0, 0.0, 0.0]), 'bcc', c_over_a=1.6)[0]['family'] == '{100}'


def _sheet_cascade(normal, c_over_a=IDEAL, a=3.2, n_side=5, survivors_offset=None):
    """Lines whose sites lie on a plane of the given normal; one surviving interstitial per line when asked."""
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    e1 = np.cross(normal, [0.3, 0.5, 0.8]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    coords, lines = [], []
    for i in range(n_side):
        for j in range(n_side):
            site = 100.0 + a * (i * e1 + j * e2)
            k = len(coords)
            coords.append([*site, 0, 1, 0])
            pts = [k]
            if survivors_offset is not None:
                coords.append([*(site + np.asarray(survivors_offset, float)), 1, 1, 1])
                pts.append(k + 1)
            lines.append({'points': pts})
    cascade = {'structure': 'hcp', 'lat_param': a, 'lat_c': a * c_over_a, 'coords': coords,
               'clusters': {'1': list(range(len(coords)))}}
    return cascade, lines


def test_fitted_sheet_on_a_rotated_prism_plane_is_accepted_and_named():
    # a sheet with its normal along a2 (120 degrees from x): the old table called this {10-10}, 60 degrees off
    normal = [-0.5, math.sqrt(3) / 2, 0.0]
    cascade, lines = _sheet_cascade(normal)
    fit = calculate_habit_plane(lines, cascade, '1')
    assert fit['crystal_plane']['family'] == '{11-20}'
    assert fit['crystal_plane']['specific_indices'] == (1, -2, 1, 0)
    assert fit['confidence'] == 'high' and fit['angle_deviation'] < 1e-4


def test_surviving_interstitials_join_the_fit_with_their_weight():
    # sites on the basal plane; the surviving atoms on a plane tilted 40 degrees from it
    cascade, lines = _sheet_cascade([0.0, 0.0, 1.0])
    tilt = math.radians(40.0)
    tilted = np.array([math.sin(tilt), 0.0, math.cos(tilt)])
    e1 = np.cross(tilted, [0.3, 0.5, 0.8]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(tilted, e1)
    centre = np.array([c[:3] for c in cascade['coords']]).mean(axis=0)
    survivors = np.array([centre + 3.2 * ((i - 2) * e1 + (j - 2) * e2) for i in range(5) for j in range(5)])
    angle = lambda fit: math.degrees(math.acos(min(1.0, abs(float(np.dot(fit['normal'], tilted))))))
    sites_only = calculate_habit_plane(lines, cascade, '1')
    assert angle(sites_only) == pytest.approx(40.0, abs=1e-6)
    assert 'n_survivors' not in sites_only
    weighted = calculate_habit_plane(lines, cascade, '1', survivor_points=survivors, survivor_weight=3.0)
    heavy = calculate_habit_plane(lines, cascade, '1', survivor_points=survivors, survivor_weight=1000.0)
    assert weighted['n_survivors'] == 25 and weighted['survivor_weight'] == 3.0
    assert angle(heavy) < angle(weighted) < angle(sites_only)
    assert angle(heavy) < 0.5
    # weight zero, or no survivors: the fit is the sites alone
    assert np.allclose(calculate_habit_plane(lines, cascade, '1', survivor_points=survivors, survivor_weight=0.0)['normal'],
                       sites_only['normal'])
