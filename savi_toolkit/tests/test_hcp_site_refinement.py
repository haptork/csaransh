"""HD-009. Test the inverse problem separately from the initial graph search."""

from copy import deepcopy

import numpy as np
import pytest
from test_hcp_direct_field import UNIT, A, C, P, cloud, lattice
from test_hcp_site_network import record, row

from savi import hcp_site_network as d
from savi import hcp_site_refinement as r


def test_balance_modes_and_shared_endpoints():
    lines = [
        dict(points=[[0, 0, 0], [1, 0, 0]]),
        dict(points=[[1, 0, 0], [0, 0, 0]]),
        dict(points=[[1, 0, 0], [0, 0, 0]]),
        dict(points=[[1, 1, 1], [1, 1, 1]]),
    ]
    m = r.incidence(lines)
    modes = np.asarray(list(r.modes(m)))
    assert np.linalg.matrix_rank(modes) == 3
    assert np.all(m @ modes.T == 0)
    assert set(np.unique(modes)) <= {-1, 0, 1}


def test_angle_derivative():
    p = np.array([[1.0, 0, 0], [0, 1.0, 0], [-1.0, 0, 0], [0, -1.0, 0]])
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    x = np.array([[0.2, 0.2, 0.75], [-0.12, 0.4, -0.8]])
    weights = np.array([1.1, -0.8])

    def value(p):
        return (
            weights
            @ r.responses(
                x, [dict(points=np.vstack((p, p[0])))], dict(a=1.0, center=0.0)
            )[:, 0]
        )

    grad = r.vertex_gradient(x, p, edges, np.tile(weights, (4, 1)))
    for t in np.eye(12).reshape(-1, 4, 3):
        expected = (value(p + t * 1.0e-6) - value(p - t * 1.0e-6)) / 2.0e-6
        assert (grad * t).sum() == pytest.approx(expected, abs=1.0e-8)


@pytest.mark.parametrize("axis,expected", [(0, A), (2, C)])
@pytest.mark.parametrize("offset", [-0.3, 0.3])
def test_wrong_step_and_size(axis, expected, offset):
    # A prismatic cut with real extra occupants. Apply the arctan jump to
    # the ideal coordinates, independently of the forward facet predictor.
    X = lattice() + [0.25, 0.03, 0]
    x = X[:, axis]
    y = np.linalg.norm(np.delete(X, axis, axis=1), axis=1)
    step = UNIT[axis]
    R = 2.7
    insert = X[(y < R) & (x >= 0) & (x < step)].copy()
    insert[:, axis] -= step / 2
    X[:, axis] += np.sign(x) * 0.5 * step * (0.5 + np.arctan2(R - y, abs(x)) / np.pi)
    p = np.vstack((X, insert))
    p += np.random.default_rng(79).normal(0, 0.03, p.shape)
    f = d.prepare(dict(positions=p, center_A=np.zeros(3), radius_A=R + 1), UNIT)
    ids = d.observations(f)
    t = np.linspace(0, np.pi * 2, 49)
    points = (R + offset) * np.roll(
        np.c_[np.cos(t), np.sin(t), np.zeros_like(t)], axis - 2, axis=1
    )
    points[-1] = points[0]
    line = dict(
        points=points.tolist(),
        closed=True,
        span_A=np.linalg.norm(np.diff(points, axis=0), axis=1).sum(),
        burgers_vector=([-0.5, -1 / np.sqrt(12), 0] if axis == 0 else [0, 0, -0.8]),
        burgers_type=P if axis == 0 else "c/2",
    )
    diag = dict(
        score=-100.0, alignment=1.0, model_norm2=1.0, **d.support(f, [line], ids)
    )
    [new], info = d.remodel(f, [line], ids, diag)
    assert new["burgers_type"] == expected
    assert abs(new["span_A"] / (2 * np.pi) - R) < 0.1
    assert info["relative_budget_error"] < diag["relative_budget_error"]
    assert min(np.ravel(info["refinement"]["family"]["gains"])) >= 0.04
    assert d.remodel(dict(f, excess=np.zeros(1)), [line], ids, diag) == ([line], diag)


def test_wide_axial_pair_and_replay():
    result = row(cloud([([0, 0, 0.8], 9, 0), ([0, 0, 0.8], 4, 0)], 0.01, 9))
    assert min(result["info"]["pair_test"]["radial_fit"]["landing_reduction"]) > 0.03
    for l, radius in zip(result["lines"], [9.0, 4.0], strict=True):
        assert l["closed"] and l["burgers_type"] == "c/2"
        assert l["span_A"] == pytest.approx(radius * 2 * np.pi, rel=0.03)
        radii = np.linalg.norm(np.asarray(l["points"])[:, :2], axis=1)
        assert np.max(abs(radii - radius)) < 0.2
    data = record([result])
    old = deepcopy(data)
    old["hcp_direct"] = "HD-008.1"
    with pytest.raises(ValueError):
        d.validate(old)
    old["hcp_partial_analysis"]["version"] = "HD-008.1"
    assert all(v["version"] == "HD-008.1" for v in d.networks(old).values())
    assert d.validate(data)["version"] == d.VERSION
    old["hcp_direct"] = old["hcp_partial_analysis"]["version"] = "HD-009.1"
    assert all(v["version"] == "HD-009.1" for v in d.networks(old).values())
    old["hcp_direct"] = old["hcp_partial_analysis"]["version"] = "HD-010.1"
    assert all(v["version"] == "HD-010.1" for v in d.networks(old).values())


def test_separated_axial_rims_from_a_shared_arc():
    X = lattice()
    x, y, z = (X - [0.28, -0.23, 0]).T
    p = X.copy()
    for rad, sign in [(6.0, 1), (3.0, -1)]:
        gap = rad * (1 + sign * 0.06 * np.cos(2 * np.arctan2(y, x) - 0.37)) - np.hypot(
            x, y
        )
        p[:, 2] += 0.4 * np.sign(z) * (0.5 + np.arctan2(gap, abs(z)) / np.pi)
    p += np.random.default_rng(127).normal(0, 0.022, p.shape)
    result = row(dict(positions=p, center_A=np.zeros(3), radius_A=7.0))
    assert [line["burgers_type"] for line in result["lines"]] == ["c/2", "c/2"]
    evidence = result["info"]["pair_test"]
    np.testing.assert_allclose(
        evidence["radial_fit"]["mean_radii_a"], [6.0, 3.0], atol=0.15
    )
    if "shared_arc_gain" in evidence:
        assert np.min(evidence["shared_arc_gain"]) >= 0.002


@pytest.mark.parametrize("basal", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("observed", ["partial", "full", "none"])
def test_open_step_evidence(basal, reverse, observed):
    # A smooth, signed translation sampled on the HCP lattice. Subtract
    # actual nearest sites so a change of reference cannot insert a step.
    X = lattice()
    X = X[np.linalg.norm(X, axis=1) < 9]
    half = np.array([0, 0, 0.8])
    p = np.array([0.5, 1 / np.sqrt(12), 0])
    a = np.array([1.0, 0, 0])
    small, large = (p + half, a + half) if basal else (half, 2 * half)
    step = {"partial": small, "full": large, "none": np.zeros(3)}[observed]
    x = X - np.tanh(X[:, 2:3] / 2) * step / 2
    u, _ = r.assign(x, [0, 0, 0.4], UNIT)
    f = dict(
        a=1.0, center=np.zeros(3), x=x, u=u, unit=UNIT,
        excess=np.array([10]), R=3, origin=np.array([0, 0, 0.4]),
    )
    t = np.linspace(0, -2 * np.pi, 49)
    ring = 2.5 * np.c_[np.cos(t), np.sin(t), np.zeros_like(t)]
    ring[-1] = ring[0]
    if reverse:
        ring = ring[::-1]
        small, large = -small, -large
    seed = [dict(points=ring, burgers_vector=small)]
    trial = [dict(points=ring, burgers_vector=large)]
    edit = dict(branches=[0], before=["c/2+p" if basal else "c/2"],
                after=["c/2+a" if basal else C])
    check = r.local_step(f, seed, trial, edit)
    assert check["veto"] == (observed == "partial")
    assert r.local_step(dict(f, excess=np.array([-10])), seed, trial, edit) is None
    seed[0]["points"] = ring[:-1]
    assert r.local_step(f, seed, trial, edit) is None


def test_outer_motion_preserves_supported_second_ring():
    result = row(cloud([([0, 0, 0.8], 9, 0), ([0, 0, 0.8], 4, 0)], 0.01, 9))
    f = d.prepare(cloud([([0, 0, 0.8], 9, 0), ([0, 0, 0.8], 4, 0)], 0.01, 9), UNIT)
    ids = d.observations(f)
    lines = result["lines"]
    diag = d.support(f, lines, ids)
    # Stress the removal check with a contradictory population sign.
    f["excess"] = np.array([-np.sign(diag["implied_atoms"])])
    assert d.check_detached_rings(f, lines, ids, diag) == (lines, diag)
