"""
Migration utilities for SAVI cascade data format.

Converts legacy (v0) cascade dicts to v1.0 snake_case format.
"""
import logging

import json
import pickle
from pathlib import Path

logger = logging.getLogger(__name__)

CURRENT_VERSION = "1.0"

# --- Key rename maps ---

# Top-level cascade dict keys: old -> new
_TOP_LEVEL_RENAMES = {
    "boxSize": "box",
    "latticeConst": "lat_param",
    "latticeConstC": "lat_c",
    "covera": "ca_ratio",
    "clusterSizes": "cluster_sizes",
    "clusterClasses": "cluster_classes",
    "isPkaGiven": "has_pka",
    "potentialUsed": "potential",
    "simulationCode": "code",
    "simulationTime": "sim_time",
    "xyzFilePath": "xyz_file",
    "xyzColumnStart": "xyz_col_start",
    "extraColumns": "extra_cols",
    "originType": "origin_type",
    "coDefects": "co_defects",
    "extraCols": "extra_cols",
    "max_cluster_size_I": "max_sia_size",
    "max_cluster_size_V": "max_vac_size",
    "in_cluster_I": "clust_frac_sia",
    "in_cluster_V": "clust_frac_vac",
    "in_cluster": "clust_frac",
    "infile": "input_source",
    "siavenu": "n_free_sia",
    "rectheta": "pka_theta",
    "recphi": "pka_phi",
}

# Keys inside 'expr' that get flattened to top level
_EXPR_RENAMES = {
    "loops": "loops",
    "loop_statistics": "loop_stats",
    "hulls": "hulls",
    "linesData": "lines",
    "compLines": "components",
    "borderPoints": "border_points",
    "bulkPoints": "bulk_points",
    "borderSizes": "border_sizes",
    "boundaryDefects": "n_boundary",
    "reduction": "n_reduction",
}


def detect_version(cascade):
    """Return version string from cascade, or '0' for legacy."""
    return cascade.get("version", "0")


def _rename_keys(d, rename_map):
    """Rename keys in a dict according to rename_map. Returns new dict."""
    out = {}
    for k, v in d.items():
        new_key = rename_map.get(k, k)
        out[new_key] = v
    return out


def migrate_one(cascade, _quiet=False):
    """Convert a single legacy (v0) cascade dict to v1.0 format.

    Returns a new dict (does not modify the original).
    """
    if detect_version(cascade) >= "1.0":
        return cascade  # already migrated

    if not _quiet:
        cid = cascade.get("id", cascade.get("infile", "?"))
        logger.warning(
            "Legacy v0 cascade detected (id=%s). Auto-migrating to v1.0.",
            cid,
        )

    c = _rename_keys(cascade, _TOP_LEVEL_RENAMES)

    # Flatten 'expr' sub-dict to top level
    expr = c.pop("expr", {})
    if expr:
        for old_key, new_key in _EXPR_RENAMES.items():
            if old_key in expr:
                c[new_key] = expr[old_key]

    # Stamp version
    c["version"] = CURRENT_VERSION

    return c


def migrate(cascades, _quiet=False):
    """Convert a list of legacy (v0) cascade dicts to v1.0 format.

    Returns a new list.
    """
    n_legacy = sum(1 for c in cascades if detect_version(c) < "1.0")
    if n_legacy and not _quiet:
        logger.warning(
            "%d legacy v0 cascade(s) detected. Auto-migrating to v1.0.",
            n_legacy,
        )
    return [migrate_one(c, _quiet=True) for c in cascades]


def save_cascade(obj, path, fmt=None, indent=None):
    """Save a cascade (dict) or list of cascades as pickle or JSON.

    Format is chosen by `fmt` ("pickle"|"json") if given, else by the file
    suffix (".json" -> JSON, anything else -> pickle). JSON output is passed
    through `convert_numpy`, so numpy arrays/scalars become plain lists/numbers,
    tuples become lists, sets become lists and dict keys become strings.
    """
    path = Path(path)
    if fmt is None:
        fmt = "json" if path.suffix == ".json" else "pickle"
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "json":
        from .cascade_to_json import convert_numpy
        with open(path, "w") as f:
            json.dump(convert_numpy(obj), f, indent=indent)
    else:
        with open(path, "wb") as f:
            pickle.dump(obj, f)
    return path


def load_cascade(path):
    """Load a cascade file saved as pickle or JSON (chosen by suffix).

    Returns whatever was stored (a dict or a list of dicts). Unlike
    `load_and_migrate`, this does no version migration — use it for round-
    tripping SAVI's own main output in either format.
    """
    path = Path(path)
    if path.suffix == ".json":
        with open(path, "r") as f:
            return json.load(f)
    with open(path, "rb") as f:
        return pickle.load(f)


def load_and_migrate(file_path, limit=None, offset=0):
    """Load cascades from JSON/pickle, auto-migrate if v0, save alongside as _v1.

    offset/limit slice the data before migration. When offset > 0 (chunked run),
    the _v1 file is NOT written to avoid partial overwrites across parallel jobs.
    Returns the (migrated) list of cascade dicts.
    """
    file_path = Path(file_path)
    if file_path.suffix == ".pickle":
        with open(file_path, "rb") as f:
            data = pickle.load(f)
    else:
        with open(file_path, "r") as f:
            data = json.load(f)

    if isinstance(data, dict):
        if "data" in data and isinstance(data["data"], list):
            data = data["data"]
        else:
            data = [data]

    # Handle nested lists if they occur (e.g. [[cascade, ...]] or mixed
    # [dict, [dict, dict], ...]). Flatten one level wherever a list element
    # is itself a list; drop anything that isn't a dict.
    if isinstance(data, list) and any(isinstance(x, list) for x in data):
        logger.warning(f"Nested list detected in {file_path.name}. Flattening.")
        flat = []
        for item in data:
            if isinstance(item, list):
                flat.extend(sub for sub in item if isinstance(sub, dict))
            elif isinstance(item, dict):
                flat.append(item)
            else:
                logger.warning(
                    "Skipping non-dict element of type %s in %s",
                    type(item).__name__, file_path.name,
                )
        data = flat

    if offset:
        data = data[offset:]
    if limit:
        data = data[:limit]

    if data and detect_version(data[0]) < "1.0":
        n = len(data)
        data = migrate(data, _quiet=True)
        print(f"  {n} legacy v0 cascade(s) detected. Auto-migrating to v1.0.")
        # Save _v1 only for full-file loads; skip for chunked runs to avoid partial overwrites
        if not offset:
            out_path = file_path.parent / f"{file_path.stem}_v1{file_path.suffix}"
            try:
                if out_path.suffix == ".pickle":
                    with open(out_path, "wb") as f:
                        pickle.dump(data, f)
                else:
                    with open(out_path, "w") as f:
                        json.dump(data, f, indent=2)
                print(f"  Migrated data saved to: {out_path.name}")
            except OSError as e:
                print(f"  !! WARNING: Could not save migrated data to {out_path.name}: {e}")

    return data


def migrate_file(input_path, output_path=None):
    """Load JSON/pickle, migrate all cascades, save.

    If output_path is None, overwrites input_path.
    """
    input_path = Path(input_path)
    if output_path is None:
        output_path = input_path
    else:
        output_path = Path(output_path)

    # Load
    if input_path.suffix == ".pickle":
        with open(input_path, "rb") as f:
            data = pickle.load(f)
    else:
        with open(input_path, "r") as f:
            data = json.load(f)

    # Normalise to list
    if isinstance(data, dict):
        if "data" in data and isinstance(data["data"], list):
            data = data["data"]
        else:
            data = [data]

    # Migrate
    data = migrate(data)

    # Save
    if output_path.suffix == ".pickle":
        with open(output_path, "wb") as f:
            pickle.dump(data, f)
    else:
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)

    logger.info(f"Migrated {len(data)} cascade(s) → {output_path}")
