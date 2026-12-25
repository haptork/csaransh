"""HD-006. Known lattice displacements with no archived geometry or atom labels."""

from copy import deepcopy

import numpy as np
import pytest
from savi import hcp_direct_field as d
from savi.cascade_to_json import hcp_partial_networks_for_export
from savi.hcp_partial_network import cascade_partial_networks

UNIT = np.array([1.0, np.sqrt(3.0), 1.6])
BOX = UNIT * [40, 24, 24]
A, P, C, CA = "1/3<11-20>", "1/3<10-10>", "<0001>", "1/3<11-23>"
SLIPS = {A: [1, 0, 0], P: [0, 1 / np.sqrt(3), 0], C: [0, 0, 1.6], CA: [1, 0, 1.6]}


def lattice():
    cells = np.indices((37, 21, 23)).reshape(3, -1).T - [18, 10, 11]
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0, 1 / 3, 0.5], [0.5, 5 / 6, 0.5]])
    return UNIT * (cells[:, None] + basis).reshape(-1, 3) + [0, 0, 0.4]


def cloud(slips, noise=0.0, radius=7.0, shift=None):
    """Smoothly fading planar jump inside a disc or two half-discs. Kinematic test."""
    X = lattice()
    x, y, z = X.T
    p = X.copy()
    for b, r, side in slips:
        reach = r - np.hypot(x, y)
        if side:
            reach = np.minimum(reach, side * x)
        f = np.sign(z) / 2 * (0.5 + np.arctan2(reach, abs(z)) / np.pi)
        p += f[:, None] * b
    p += np.random.default_rng(37).normal(size=p.shape) * noise
    center = np.zeros(3)
    if shift is not None:
        center += shift
        p += center
        np.random.default_rng(17).shuffle(p, axis=0)
    return {"positions": p, "center_A": center, "radius_A": radius + 1.0}


def row(window, cid=1):
    lines, info = d.reconstruct(window, UNIT, cid)
    return {"lines": lines, "info": info, "cluster": cid, "unit": UNIT, "box": BOX}


def record(rows):
    return {
        "structure": "hcp",
        "hcp_direct": d.VERSION,
        "hcp_partial_analysis": d.assemble(rows),
    }


@pytest.mark.parametrize("noise", [0, 0.025])
def test_null(noise):
    w = cloud([], noise, 4)
    w["positions"][:] = w["positions"] @ np.array(
        [[1.01, 0.02, 0], [0, 1, 0], [0, 0.01, 1.0]]
    )
    assert not row(w)["lines"]


@pytest.mark.parametrize("family", list(SLIPS))
def test_quantized_jump(family):
    lines = d.assemble([row(cloud([(SLIPS[family], 7, 0)], 0.025))])["branches"]
    assert len(lines) == 1 and lines[0]["closed"]
    l = lines[0]
    assert l["burgers_type"] == family
    assert l["span_A"] == pytest.approx(2 * np.pi * 7, rel=0.12)
    b = np.asarray(l["burgers_vector"])
    assert min(np.linalg.norm(b - s * np.array(SLIPS[family])) for s in [-1, 1]) < 1e-7


def test_split():
    b = [0.5, 1 / np.sqrt(12), 0]
    r = row(cloud([(b, 9, 0), ([0.5, -b[1], 0], 4, 0)], 0.01, 9))
    assert sorted(x["burgers_type"] for x in d.assemble([r])["branches"]) == [P, P]


def test_two_junctions_and_shared_edge(monkeypatch):
    w = cloud([(SLIPS[P], 6, 1), (SLIPS[C], 6, -1)], radius=6)
    r = row(w)

    def forbidden(*args, **kwargs):
        raise AssertionError("legacy network")

    monkeypatch.setattr("savi.hcp_partial_network.build_network", forbidden)
    monkeypatch.setenv("SAVI_HCP_PARTIAL_DRAW", "network")
    cas = record([r])
    (net,) = hcp_partial_networks_for_export(cas)
    assert sorted(l["burgers_type"] for l in net["lines"]) == sorted([C, P, "c+p"])
    assert len(net["nodes"]) == 2 and all(
        x["residual_A"] < 1.0e-7 for x in net["nodes"]
    )
    assert not net["closed_by_measurement"] and net["conserved_by_fit"]
    assert not net["links"] and all(
        x["counted"] and not x["bond_circuits"] for x in net["lines"]
    )
    assert sum(net["counted_length"].values()) == pytest.approx(
        6 * (2 * np.pi + 2), rel=0.1
    )
    cas["hcp_partial_analysis"]["branches"].pop()
    with pytest.raises(ValueError):
        cascade_partial_networks(cas)


def test_duplicate_image_and_permutation():
    slips = [(SLIPS[P], 7, 0)]
    r = row(cloud(slips, 0.01))
    other = row(cloud(slips, 0.01, shift=BOX), 2)
    assert r["lines"][0]["span_A"] == pytest.approx(
        other["lines"][0]["span_A"], rel=0.01
    )
    selected = d.assemble([other, r])
    assert len(selected["branches"]) == 1
    assert selected["windows"][1]["status"] == "overlapping_window"


def test_input_contract_and_abstention():
    with pytest.raises(RuntimeError):
        d.analyze({}, {"status": "evaluated", "mode": "windows"}, True)
    with pytest.raises(ValueError):
        d.validate({"hcp_partial_analysis": {"branches": []}})
    with pytest.raises(ValueError):
        d.reconstruct(cloud([]), [1, 1, 1], 0)
    assert (
        d.reconstruct(dict(cloud([]), radius_A=50.0), UNIT, 1)[1]["status"]
        == "window_too_large"
    )
    r = record([])
    assert hcp_partial_networks_for_export(r) == []
    for key in ["traced_branches", "basal_parent_winding", "bond_circuit_scan"]:
        other = deepcopy(r)
        other["hcp_partial_analysis"][key] = [{}]
        with pytest.raises(ValueError):
            d.validate(other)
    r["hcp_partial_analysis"]["branches"] = [{"method": "reciprocal_bond_circuits"}]
    with pytest.raises(ValueError):
        d.validate(r)




def test_no_legacy_replay_in_direct_mode(monkeypatch, tmp_path):
    from savi import easy

    mixed = {
        "structure": "hcp",
        "hcp_partial_analysis": {"source": "anuvikar_all_single_sites"},
    }
    # A fresh direct request must fail before the dislocation stage for a legacy record.
    monkeypatch.setattr("savi.migrate.load_and_migrate", lambda _: [mixed])
    p = tmp_path / "input.pickle"
    p.touch()
    with pytest.raises(ValueError, match="direct-only record"):
        easy.process_json(
            str(p),
            hcp_direct=True,
            detect_partials=True,
            visualize=False,
            run_ml_enrichment=False,
        )


def test_direct_switch_rejects_legacy_export(monkeypatch):
    monkeypatch.setenv("SAVI_HCP_PARTIAL_DRAW", "direct")
    old = {"structure": "hcp", "hcp_partial_analysis": {"branches": []}}
    with pytest.raises(ValueError, match="direct-only record"):
        hcp_partial_networks_for_export(old)
    with pytest.raises(ValueError, match="direct-only record"):
        cascade_partial_networks(old)
