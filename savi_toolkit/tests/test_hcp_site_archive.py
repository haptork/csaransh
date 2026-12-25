"""Cache, replay and perturb only registered HCP windows."""

from copy import deepcopy

import numpy as np
import pytest
from test_hcp_direct_field import BOX, SLIPS, UNIT, P, cloud

from savi import hcp_site_archive as archive
from savi import hcp_site_network as d


def source(empty=False):
    rims = []
    if not empty:
        w = cloud([(SLIPS[P], 4, 0)], 0.01, 4)
        w["rows"] = np.arange(len(w["positions"]))
        rims.append(dict(cluster_id=5, displacement_window=w))
    return dict(
        mode="direct_displacement",
        status="evaluated",
        unit=UNIT,
        lengths=BOX,
        regions=dict(rims=rims),
    )


def test_empty_and_no_replace(tmp_path):
    path = tmp_path / "empty.npz"
    archive.save_site_windows(path, source(True))
    assert archive.load_site_windows(path) == []
    assert not archive.refit_site_windows(path)["hcp_partial_analysis"]["branches"]
    with pytest.raises(FileExistsError):
        archive.save_site_windows(path, source())
    assert archive.load_site_windows(path) == []


def test_corrupt_input(tmp_path):
    path = tmp_path / "test.npz"
    native = source()
    with pytest.raises(ValueError):
        archive.save_site_windows(path, dict(native, mode="other"))
    assert not path.exists()
    native["regions"]["rims"] *= 2
    with pytest.raises(ValueError):
        archive.save_site_windows(path, native)
    archive.save_site_windows(path, source())
    with np.load(path, allow_pickle=False) as f:
        arrays = dict(f)
    assert "rows" not in arrays and all(a.dtype.kind != "O" for a in arrays.values())
    for key, val in [
        ("positions", np.array([[np.nan, 0, 0]])),
        ("offsets", np.array([1, 2])),
        ("unit", np.ones(3)),
        ("halo_a", np.array([-1.0])),
    ]:
        np.savez(path, **dict(arrays, **{key: val}))
        with pytest.raises(ValueError):
            archive.load_site_windows(path)


def test_numpy_only_and_repeatability(tmp_path, monkeypatch):
    def forbidden(*a, **kw):
        raise AssertionError("Unexpected acquisition or non-site measurement")

    for target in [
        "hcp_site_network.library",
        "hcp_site_signatures.native_keys",
        "hcp_bond_partials.reconstruct",
        "hcp_direct_field.reconstruct",
        "hcp_partial_network.build_network",
    ]:
        monkeypatch.setattr("savi." + target, forbidden)
    native = source()
    path = tmp_path / "cache.npz"
    archive.save_site_windows(path, native)
    windows = archive.load_site_windows(path)
    np.testing.assert_array_equal(
        windows[0]["window"]["positions"],
        native["regions"]["rims"][0]["displacement_window"]["positions"],
    )
    x = archive.refit_site_windows(path)
    assert len(d.validate(x)["branches"]) == 1
    before = deepcopy(x)
    y = archive.refit_site_windows(path, sigma_a=0.01)
    assert y["hcp_site_perturbation"]["sigma_a"] == 0.01
    windows[0]["window"]["positions"] = windows[0]["window"]["positions"][::-1]
    assert y == archive.fit_site_windows(windows, sigma_a=0.01)
    result = archive.compare_site_reports(x, y, BOX, 1.0)
    assert result["counts"]["same_cluster"] == result["counts"]["samples"] > 0
    assert x == before
    z = deepcopy(x)
    analysis = z["hcp_partial_analysis"]
    analysis["windows"][0]["cluster_id"] = 6
    line = analysis["branches"][0]
    line["cluster_id"] = 6
    line["points"] = (np.array(line["points"]) + BOX).tolist()
    counts = archive.compare_site_reports(x, z, BOX, 1.0)["counts"]
    assert counts["same_cluster"] == 0 and counts["same"] == counts["samples"]
    empty = archive.fit_site_windows([])
    missing = archive.compare_site_reports(x, empty, BOX, 1.0)["counts"]
    assert missing["samples"] > 0 and missing["near"] == 0
    with pytest.raises(ValueError):
        archive.refit_site_windows(path, sigma_a=-0.01)


def test_mixed_metrics_rejected(tmp_path):
    with pytest.raises(ValueError):
        archive.write_site_windows(
            tmp_path / "mixed.npz", [dict(window={}, box=2 * BOX)], unit=UNIT, box=BOX
        )


def test_noisy_short_split_keeps_measured_closing_path(monkeypatch):
    from test_hcp_direct_field import CA

    w = cloud([(SLIPS[CA], 4.0, 0)], 0.0, 4.0)
    w["positions"] += np.random.default_rng(102).normal(0, 0.05, w["positions"].shape)
    original = d.resolve_short_split
    seeds = []

    def capture(f, lines, ids, diag):
        seeds.append((f, deepcopy(lines), ids, diag))
        return original(f, lines, ids, diag)

    monkeypatch.setattr(d, "resolve_short_split", capture)
    lines, info = d.reconstruct(w, UNIT, 1)
    (ring,) = lines
    assert ring["burgers_type"] == CA and ring["closed"]
    assert abs(ring["span_A"] / (8 * np.pi) - 1) < 0.15
    if seeds:
        f, initial, ids, diag = seeds[0]
        assert len(initial) == 3
        assert min(np.ravel(info["short_split"]["local_gains"])) >= 0.01
        edges = {
            frozenset([tuple(p), tuple(q)])
            for l in initial
            for p, q in zip(l["points"], l["points"][1:])
        }
        assert all(
            frozenset([tuple(p), tuple(q)]) in edges
            for p, q in zip(ring["points"], ring["points"][1:])
        )
        # If the measured displacement agrees with the split, keep both arms.
        field = dict(f, u=f["u"].copy())
        field["u"][ids] = d.facet_shift(f["x"][ids], initial, f)
        assert original(field, initial, ids, diag)[0] == initial


def test_one_perturbation_per_periodic_position():
    x = np.array([[0.0, 0.0, 0.0], [0.1, -0.8, 0.75]])
    rows = [
        dict(box=BOX, unit=UNIT, cluster=4, window=dict(positions=x)),
        dict(box=BOX, unit=UNIT, cluster=7, window=dict(positions=x[::-1] + BOX)),
    ]
    left, right = archive._perturb(rows, 0.01, 812)
    y = left["window"]["positions"]
    np.testing.assert_allclose(y, right["window"]["positions"] - BOX, atol=1e-12)
    np.testing.assert_array_equal(
        y, archive._perturb(rows[::-1], 0.01, 812)[1]["window"]["positions"]
    )
    assert not np.allclose(y[0] - x[0], y[1] - x[1])
