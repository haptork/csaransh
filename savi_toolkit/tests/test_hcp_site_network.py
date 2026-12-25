"""HD-008 site assignments, known shifts, model selection and report boundaries."""

import json
import os
from copy import deepcopy

import numpy as np
import pytest
from savi import hcp_site_network as sites
from savi import hcp_site_signatures as sig
from savi.cascade_to_json import hcp_partial_networks_for_export
from savi.easy import _hcp_reconstruction_options
from savi.hcp_partial_network import cascade_partial_networks
from test_hcp_direct_field import BOX, CA, SLIPS, UNIT, A, C, P, cloud


def row(w, cid=1):
    lines, info = sites.reconstruct(w, UNIT, cid)
    return dict(unit=UNIT, cluster=cid, box=BOX, lines=lines, info=info)


def record(rows):
    return dict(
        structure="hcp",
        hcp_direct=sites.VERSION,
        hcp_partial_analysis=sites.assemble(rows),
    )


def test_point_defect_occupancy():
    w = cloud([], radius=3)
    x = w["positions"]
    i, j = np.argsort(np.linalg.norm(x, axis=1))[:2]
    x[i] = x[j] + [0.014, -0.012, 0.008]
    field = sig.prepare(w, UNIT)
    assert sorted(field["excess"]) == [-1, 1]
    assert sorted(field["multiple"])[-3:] == [1, 2, 2]
    np.testing.assert_allclose(field["u"] + field["X"], field["x"], atol=1.0e-12)
    r = row(w)
    assert not r["lines"]
    assert r["info"]["empty_sites"] == r["info"]["extra_atoms"] == 1


def test_same_field_with_native_measurements():
    path = os.environ.get("ANUVIKAR_LIB")
    if not path:
        pytest.skip("Set ANUVIKAR_LIB to test native signatures")
    w = cloud([(SLIPS[CA], 4, 0)], noise=0.022, radius=4, shift=BOX)
    baseline = sig.prepare(w, UNIT)
    native = sig.prepare(w, UNIT, sig.library(path))
    np.testing.assert_array_equal(native["keys"], baseline["keys"])
    np.testing.assert_allclose(native["u"], baseline["u"], atol=1.0e-12)
    for h in [np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])]:
        a, b = (sig.profile(f, h, np.zeros(3), 3.5, 0.8) for f in [native, baseline])
        np.testing.assert_allclose(a, b, atol=1.0e-12)


@pytest.mark.parametrize("family", [P, A, C, CA])
def test_small_and_full_rims(family):
    for radius in (2.5, 4):
        result = row(cloud([(SLIPS[family], radius, 0)], 0.015, radius))
        (branch,) = sites.assemble([result])["branches"]
        assert branch["burgers_type"] == family and branch["closed"]
        assert branch["span_A"] == pytest.approx(2 * np.pi * radius, rel=0.16)
        assert result["info"]["folded_gain"] > result["info"]["inverted_gain"]


@pytest.mark.parametrize(
    "family,first,second",
    [
        ("c/2", [0, 0, 0.8], [0, 0, 0.8]),
        (P, [0.5, 1 / np.sqrt(12), 0], [0.5, -1 / np.sqrt(12), 0]),
    ],
)
def test_split_pair(family, first, second):
    result = row(cloud([(first, 8, 0), (second, 6, 0)], 0.01, 8))
    lines = sites.assemble([result])["branches"]
    assert [l["burgers_type"] for l in lines] == [family, family]
    assert min(result["info"]["pair_test"]["gains"]) > 0
    np.testing.assert_allclose(
        [l["span_A"] for l in lines], np.array([8, 6]) * 2 * np.pi, rtol=0.12
    )
    b = np.sum([l["burgers_vector"] for l in lines], axis=0)
    assert min(np.linalg.norm(b - s * np.add(first, second)) for s in [-1, 1]) < 1.0e-7


def test_balance_replay_and_contamination(monkeypatch):
    def forbidden(*a, **kw):
        raise AssertionError("Unexpected legacy reconstruction")

    for target in [
        "hcp_direct_field.reconstruct",
        "hcp_direct_field.fitting",
        "hcp_direct_field.field",
        "hcp_partial_network.build_network",
        "hcp_bond_partials.reconstruct",
        "hcp_native_partials._parent_winding",
    ]:
        monkeypatch.setattr("savi." + target, forbidden)
    monkeypatch.setenv("SAVI_HCP_PARTIAL_DRAW", "network")
    result = row(cloud([(SLIPS[P], 6, 1), (SLIPS[C], 6, -1)], radius=6))
    data = json.loads(json.dumps(record([result])))
    (n,) = hcp_partial_networks_for_export(data)
    assert sorted(l["burgers_type"] for l in n["lines"]) == sorted([P, C, "c+p"])
    assert n["conserved_by_fit"] and not n["closed_by_measurement"]
    assert len(n["nodes"]) == 2 and all(q["residual_A"] < 1.0e-6 for q in n["nodes"])
    assert not n["links"] and all(
        l["counted"] and not l["bond_circuits"] for l in n["lines"]
    )
    for patch in [
        dict(bond_circuits=True),
        dict(span_A=100.0),
        dict(points=[]),
        dict(method="direct_displacement_gradient"),
        dict(burgers_vector=[np.nan, 0.0, 1.0]),
        dict(burgers_type="misc"),
    ]:
        c = deepcopy(data)
        c["hcp_partial_analysis"]["branches"][0].update(patch)
        with pytest.raises(ValueError):
            cascade_partial_networks(c)
    data["hcp_partial_analysis"]["branches"].pop()
    with pytest.raises(ValueError):
        cascade_partial_networks(data)


def test_periodic_duplicate_and_reordering():
    slips = [(SLIPS[P], 4, 0)]
    a = row(cloud(slips, 0.02, 4))
    b = row(cloud(slips, 0.02, 4, shift=BOX), cid=4)
    assert a["lines"][0]["span_A"] == pytest.approx(b["lines"][0]["span_A"], rel=0.005)
    result = sites.assemble([a, b])
    assert (
        len(result["branches"]) == 1
        and result["windows"][1]["status"] == "overlapping_window"
    )




def test_record_route(monkeypatch):
    monkeypatch.delenv("SAVI_HCP_PARTIAL_DRAW", raising=False)
    cas = record([])
    assert _hcp_reconstruction_options({}, [cas])[::3] == (True, True)
    assert _hcp_reconstruction_options({"hcp_sites": True})[::3] == (True, True)
    for bad in [
        dict(hcp_direct=True),
        dict(detect_partials=False),
        dict(hcp_perfect="strict"),
    ]:
        with pytest.raises(ValueError):
            _hcp_reconstruction_options(bad, [cas])
    monkeypatch.setenv("SAVI_HCP_PARTIAL_DRAW", "sites")
    with pytest.raises(ValueError):
        hcp_partial_networks_for_export(dict(cas, hcp_direct="HD-006.1"))
    with pytest.raises(ValueError):
        cascade_partial_networks({"structure": "hcp"})


def test_registry_and_missing_depth():
    w = cloud([])
    p = w["positions"]
    p[(np.hypot(*p[:, :2].T) < 6.5) & (abs(p[:, 2]) <= 3.2), 1] += UNIT[1] / 3
    f = sig.prepare(w, UNIT)
    lower, upper = sig.registry_bands(f)
    assert lower["z_A"] < 0 < upper["z_A"]
    assert lower["columns"] >= 8 and upper["columns"] >= 8
    assert lower["plus"] > lower["minus"] and upper["minus"] > upper["plus"]
    depth = sig.depths(sig.layer_jump(np.array([1.0]), np.ones((1, 3)), 1, None), 1.0)
    assert all(v["jump_A"] is None for v in depth)
    with pytest.raises(ValueError):
        sig.layer_jump(np.ones(3), np.ones((3, 2)), 1, None)


def test_tilted_mixed_vector_and_bad_metric():
    w = cloud([], radius=5.5)
    x = w["positions"]
    rel = x - [0.28, -0.18, 0.1]
    n = np.ones(3) / np.sqrt(3)
    z = rel @ n
    reach = 5.3 - np.linalg.norm(rel - np.outer(z, n), axis=1)
    x += np.outer(
        np.sign(z) * 0.5 * (0.5 + np.arctan2(reach, abs(z)) / np.pi), SLIPS[CA]
    )
    x += np.random.default_rng(0).normal(0, 0.025, x.shape)
    cas = record([row(w)])
    (line,) = sites.validate(cas)["branches"]
    assert line["burgers_type"] == CA
    line["burgers_vector"] = [0.0, 0.0, 1.6]
    with pytest.raises(ValueError):
        sites.validate(cas)




@pytest.mark.parametrize("noise", [0.0, 0.025])
def test_coherent_outer_motion(noise):
    result = row(cloud([(SLIPS[CA], 7, 0)], noise, 7))
    (line,) = sites.assemble([result])["branches"]
    assert line["burgers_type"] == CA
    assert line["span_A"] == pytest.approx(14 * np.pi, rel=0.1)
    assert result["info"]["shell_coherence"] > 0.6


def test_incoherent_outer_motion():
    w = cloud([], noise=0.18, radius=7)
    result = row(w)
    assert not result["lines"] and result["info"]["status"] == "disordered_shell"
    assert result["info"]["shell_coherence"] < 0.1
