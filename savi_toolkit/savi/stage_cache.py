"""
Internal shared cache for multi-stage SAVI processing.

The cache is stored inside each cascade dict under a private key so that
run_ml_stage and bhransha_vivechan can reuse expensive intermediates.
"""

from .utils import makeLatticeGroups

_CACHE_KEY = "_savi_stage_cache"
_LATTICE_KEY = "lattice_groups"
_LINES_KEY = "line_data_by_cluster"


def _cid_key(cid):
    return str(cid)


def _ensure_cache(cascade):
    cache = cascade.get(_CACHE_KEY)
    if not isinstance(cache, dict):
        cache = {}
        cascade[_CACHE_KEY] = cache
    return cache


def set_lattice_groups(cascade, triads, pairs):
    cache = _ensure_cache(cascade)
    cache[_LATTICE_KEY] = {"triads": triads, "pairs": pairs}


def get_or_build_lattice_groups(cascade):
    cache = _ensure_cache(cascade)
    groups = cache.get(_LATTICE_KEY)
    if isinstance(groups, dict) and "triads" in groups and "pairs" in groups:
        return groups["triads"], groups["pairs"]
    triads, pairs = makeLatticeGroups(cascade)
    set_lattice_groups(cascade, triads, pairs)
    return triads, pairs


def get_line_data(cascade, cid):
    cache = _ensure_cache(cascade)
    line_map = cache.get(_LINES_KEY)
    if not isinstance(line_map, dict):
        return None
    return line_map.get(_cid_key(cid))


def set_line_data(cascade, cid, line_data):
    cache = _ensure_cache(cascade)
    line_map = cache.get(_LINES_KEY)
    if not isinstance(line_map, dict):
        line_map = {}
        cache[_LINES_KEY] = line_map
    line_map[_cid_key(cid)] = line_data

