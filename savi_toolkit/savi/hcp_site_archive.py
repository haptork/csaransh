"""Lossless local HCP coordinates for later site fits without an atom file.

The archive stores only the inputs to the site method. No defect labels,
previous branches, atom identifiers or Python pickles are required.
"""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from savi import hcp_site_network as sites

_FORMAT = "SAVI-HCP-WINDOWS-1"
_FIELDS = {
    "format",
    "unit",
    "box",
    "clusters",
    "centres",
    "radii",
    "halo_a",
    "offsets",
    "positions",
}


def _check(arrays):
    if (
        set(arrays) != _FIELDS
        or arrays["format"].shape != ()
        or arrays["format"].item() != _FORMAT
    ):
        raise ValueError("Expected a SAVI HCP site-window archive")
    keys = arrays["clusters"]
    n = keys.size
    limits = arrays["offsets"]
    pos = arrays["positions"]
    if pos.ndim != 2:
        raise ValueError("Invalid HCP positions")
    shapes = {
        "clusters": (n,),
        "unit": (3,),
        "box": (3,),
        "centres": (n, 3),
        "radii": (n,),
        "halo_a": (n,),
        "offsets": (n + 1,),
        "positions": (len(pos), 3),
    }
    for field, shape in shapes.items():
        a = arrays[field]
        kind = "i" if field in ("clusters", "offsets") else "f"
        if a.dtype.kind != kind or a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid HCP archive field {field}")
    unit = arrays["unit"]
    if (
        min(unit) <= 0
        or abs(unit[1] / unit[0] - np.sqrt(3)) > 0.01
        or not 1 <= unit[2] / unit[0] <= 2.5
        or min(arrays["box"]) <= 0
        or np.any(arrays["radii"] < 0)
        or np.any(arrays["halo_a"] < 0)
        or np.any(keys <= 0)
        or len(np.unique(keys)) != n
        or limits[0] != 0
        or limits[-1] != len(pos)
        or np.any(limits[1:] < limits[:-1])
    ):
        raise ValueError(
            "Invalid HCP archive dimensions, cluster IDs or window offsets"
        )


def save_site_windows(path, native):
    """Save mode-128 acquisition as numeric NPZ. Refuse to replace an existing file."""
    if (
        native.get("mode") != "direct_displacement"
        or native.get("status") != "evaluated"
    ):
        raise ValueError("HCP site windows require direct coordinate capture")
    rims = native["regions"]["rims"]
    windows = [
        dict(
            cluster=item["cluster_id"], window=item["displacement_window"], halo_a=10.0
        )
        for item in rims
    ]
    write_site_windows(path, windows, unit=native["unit"], box=native["lengths"])


def write_site_windows(path, windows, *, unit, box):
    """Store already unwrapped windows, including the actual margin in units of a."""
    wins = [item["window"] for item in windows]
    for item in windows:
        if not np.array_equal(item.get("unit", unit), unit) or not np.array_equal(
            item.get("box", box), box
        ):
            raise ValueError("Mixed crystal metrics in HCP windows")
    clouds = [np.asarray(w["positions"], float) for w in wins]
    if any((p.ndim != 2 or p.shape[1] != 3) and p.shape != (0,) for p in clouds):
        raise ValueError("Expected Cartesian HCP window positions")
    arrays = dict(
        format=np.asarray(_FORMAT),
        unit=np.asarray(unit, float),
        box=np.asarray(box, float),
        clusters=np.array([item["cluster"] for item in windows])
        if windows
        else np.empty(0, dtype=np.int64),
        halo_a=np.array([item["halo_a"] for item in windows], float),
        centres=np.array([w["center_A"] for w in wins], float).reshape(-1, 3),
        radii=np.array([w["radius_A"] for w in wins], float),
        offsets=np.cumsum([0] + [len(p) for p in clouds], dtype=np.int64),
        positions=np.vstack([p.reshape(-1, 3) for p in clouds])
        if clouds
        else np.empty((0, 3)),
    )
    _check(arrays)
    target = Path(path)
    with target.open("xb") as stream:
        try:
            np.savez_compressed(stream, **arrays)
        except BaseException:
            target.unlink(missing_ok=True)
            raise


def load_site_windows(path):
    """Read and validate the local observations, preserving each unwrapped image."""
    with np.load(path, allow_pickle=False) as f:
        if len(f.files) != len(_FIELDS) or set(f.files) != _FIELDS:
            raise ValueError("Unexpected HCP window archive contents")
        arrays = dict(f)
    _check(arrays)
    windows = []
    for j, cid in enumerate(arrays["clusters"]):
        lo, hi = arrays["offsets"][j : j + 2]
        windows.append(
            dict(
                cluster=int(cid),
                halo_a=float(arrays["halo_a"][j]),
                unit=arrays["unit"].tolist(),
                box=arrays["box"].tolist(),
                window=dict(
                    center_A=arrays["centres"][j],
                    radius_A=arrays["radii"][j],
                    positions=arrays["positions"][lo:hi],
                ),
            )
        )
    return windows


def _perturb(windows, sigma_a, seed):
    """Use one jitter per atom across periodic copies and overlapping crops.

    The observations have no IDs. Identify copies by periodic position to
    about 1e-8 a, ignoring round-off from unwrapping. Sorting the unique
    positions makes the draw independent of cluster IDs and input order.
    """
    if not windows:
        return []
    box = np.asarray(windows[0]["box"], float)
    unit = windows[0]["unit"]
    a = unit[0]
    bins = np.rint(box / (1e-8 * a)).astype(np.int64)
    keys = []
    clouds = []
    for item in windows:
        if not np.array_equal(item["box"], box) or not np.array_equal(
            item["unit"], unit
        ):
            raise ValueError("Mixed crystal metrics in HCP windows")
        x = np.asarray(item["window"]["positions"], float).reshape(-1, 3)
        clouds.append(x[np.lexsort(tuple(x.T))])
        keys.append(np.rint(clouds[-1] / box * bins).astype(np.int64) % bins)
    unique, inverse = np.unique(np.vstack(keys), axis=0, return_inverse=True)
    noise = np.random.default_rng(seed).normal(0, sigma_a * a, unique.shape)
    groups = np.split(inverse.ravel(), np.cumsum([len(x) for x in clouds])[:-1])
    return [
        dict(item, window=dict(item["window"], positions=x + noise[idx]))
        for item, x, idx in zip(windows, clouds, groups)
    ]


def fit_site_windows(windows, *, sigma_a=0.0, seed=812):
    """Return a standalone site report. Optional noise is for sensitivity checks only."""
    if not np.isfinite(sigma_a) or sigma_a < 0:
        raise ValueError("Expected a finite nonnegative positional noise scale")
    rows = []
    for item in _perturb(list(windows), sigma_a, seed) if sigma_a else windows:
        win = item["window"]
        cid = item["cluster"]
        lines, info = sites.reconstruct(win, item["unit"], cid)
        if "halo_a" in item:
            info["available_halo_a"] = float(item["halo_a"])
        rows.append(
            dict(
                unit=item["unit"], box=item["box"], cluster=cid, info=info, lines=lines
            )
        )
    report = dict(
        structure="hcp",
        hcp_direct=sites.VERSION,
        hcp_partial_analysis=sites.assemble(rows),
    )
    if sigma_a:
        report["hcp_site_perturbation"] = dict(sigma_a=float(sigma_a), seed=int(seed))
    sites.networks(report)
    return report


def refit_site_windows(path, *, sigma_a=0.0, seed=812):
    """Re-register and refit a numeric archive with NumPy. No shared library is loaded."""
    return fit_site_windows(load_site_windows(path), sigma_a=sigma_a, seed=seed)


def compare_site_reports(first, second, box, a, *, distance_a=1.5):
    """Symmetric location and family agreement with no change to either report.

    Compare nearby samples in the periodic cell across all clusters. Cluster
    numbers can change. Also report agreement within the same cluster ID for
    repeats with fixed crops, to expose matches rescued by a nearby defect.
    """
    box = np.asarray(box, float)
    if (
        box.shape != (3,)
        or not np.isfinite(box).all()
        or min(box) <= 0
        or not np.isfinite([a, distance_a]).all()
        or min(a, distance_a) <= 0
    ):
        raise ValueError("Invalid cell or comparison radius")

    def samples(record):
        data = sites.validate(record)
        result = []
        for line in data["branches"]:
            result.append(
                (
                    line["line_id"],
                    line["cluster_id"],
                    line["burgers_type"],
                    sites._samples([line], 0.22 * a, box),
                )
            )
        return result

    left, right = samples(first), samples(second)

    def direction(src, dst):
        indices = {}
        for _, cid, family, points in dst:
            for key in ((), (family,), (family, cid)):
                indices.setdefault(key, []).append(points)
        trees = {
            key: cKDTree(np.vstack(items), boxsize=box)
            for key, items in indices.items()
        }
        result = []
        for lid, cid, family, points in src:

            def count(key):
                if key not in trees:
                    return 0
                return int(
                    np.count_nonzero(trees[key].query(points)[0] < distance_a * a)
                )

            result.append(
                dict(
                    line_id=lid,
                    cluster_id=cid,
                    family=family,
                    samples=len(points),
                    near=count(()),
                    same=count((family,)),
                    same_cluster=count((family, cid)),
                )
            )
        return result

    forward, reverse = direction(left, right), direction(right, left)
    counts = {
        name: sum(row[name] for row in forward + reverse)
        for name in ("samples", "near", "same", "same_cluster")
    }
    return dict(distance_a=distance_a, forward=forward, reverse=reverse, counts=counts)
