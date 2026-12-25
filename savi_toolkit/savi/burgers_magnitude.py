"""
Hybrid Burgers-vector type and magnitude inference.
"""

import math
from collections import Counter

import numpy as np

from .crystal_constants import (
    BCC_BURGERS_TYPES,
    FCC_BURGERS_TYPES,
    HCP_BURGERS_TYPES,
    get_structure,
)
from .lines_misc import get_current_crystal_physics


def _normalize(v):
    arr = np.asarray(v, dtype=float)
    n = np.linalg.norm(arr)
    if n < 1e-12:
        return None
    return arr / n


def _family_from_indices(indices):
    if indices is None:
        return "mixed"
    arr = np.asarray(indices, dtype=int).ravel()
    if arr.size == 4:
        u, v, t, w = [int(x) for x in arr]
        if w == 0:
            return "<a>"
        if u == 0 and v == 0 and t == 0:
            return "<c>"
        from .utils import get_hcp_direction_family
        return "<c/2+p>" if get_hcp_direction_family((u, v, t, w)) == "<c/2+p>" else "<c+a>"
    abs_idx = tuple(sorted(abs(int(x)) for x in arr))
    if abs_idx == (0, 0, 1):
        return "100"
    if abs_idx == (0, 1, 1):
        return "110"
    if abs_idx == (1, 1, 1):
        return "111"
    if abs_idx == (1, 1, 2):
        return "112"
    if abs_idx == (1, 2, 2):
        return "221"
    return "mixed"


def _candidate_table(structure):
    if structure == "fcc":
        return FCC_BURGERS_TYPES
    if structure == "hcp":
        return HCP_BURGERS_TYPES
    return BCC_BURGERS_TYPES


def _habit_family(habit_plane_data):
    if not isinstance(habit_plane_data, dict):
        return None
    if "family" in habit_plane_data:
        return habit_plane_data.get("family")
    crystal_plane = habit_plane_data.get("crystal_plane", {})
    return crystal_plane.get("family")


def _count_mode(comp_lines):
    vals = []
    for ln in comp_lines or []:
        dc = ln.get("defectCount", 0)
        try:
            dc = abs(int(round(float(dc))))
        except Exception:
            dc = 0
        if dc > 0:
            vals.append(dc)
    if not vals:
        return 1
    c = Counter(vals)
    return max(1, c.most_common(1)[0][0])


def _displacement_coeff_estimate(comp_lines, cascade, cid, dir_unit):
    if dir_unit is None or cid is None:
        return None
    clusters = cascade.get("clusters", {})
    if cid not in clusters and str(cid) in clusters:
        cid = str(cid)
    cluster = clusters.get(cid)
    if not cluster:
        return None
    coords = cascade.get("coords", [])
    a0 = float(cascade.get("lat_param", 1.0))
    if a0 <= 0:
        return None

    samples = []
    for ln in comp_lines or []:
        pts = ln.get("mainPoints", [])
        if len(pts) < 2:
            continue
        p0 = pts[0][1] if isinstance(pts[0], (tuple, list)) else pts[0]
        p1 = pts[-1][1] if isinstance(pts[-1], (tuple, list)) else pts[-1]
        if not isinstance(p0, (int, np.integer)) or not isinstance(p1, (int, np.integer)):
            continue
        if p0 >= len(cluster) or p1 >= len(cluster):
            continue
        g0 = cluster[p0]
        g1 = cluster[p1]
        if g0 >= len(coords) or g1 >= len(coords):
            continue
        vec = np.asarray(coords[g1][:3], dtype=float) - np.asarray(coords[g0][:3], dtype=float)
        proj = abs(float(np.dot(vec, dir_unit)))
        if proj > 1e-8:
            samples.append(proj / a0)
    if not samples:
        return None
    return float(np.median(samples))


def _direction_score(candidate, voted_family):
    """Candidates are pre-filtered by direction_family; this score simply confirms
    family membership. Returns 1.0 when the candidate's direction_family matches the
    voted family (crystallographically equivalent directions like (1,1,1) and (1,-1,1)
    both belong to the same <111> family), 0.0 otherwise."""
    if voted_family is None or voted_family == "mixed":
        return 0.5
    return 1.0 if candidate.get("direction_family") == voted_family else 0.0


def _plane_score(candidate, habit_family):
    """Return (score, active). Inactive when no habit info or candidate has no weights."""
    if not habit_family:
        return 0.5, False
    weights = candidate.get("habit_weights")
    if not weights:
        return 0.5, False
    return float(weights.get(habit_family, 0.25)), True


def _coeff_score(candidate_coeff, est, scale):
    """Return (score, active). Inactive when estimate is None."""
    if est is None:
        return 0.5, False
    diff = abs(float(candidate_coeff) - float(est))
    return math.exp(-diff / max(scale, 1e-6)), True


def _magnitude_for_candidate(candidate, cp, cascade=None):
    coeff = float(candidate["coeff"])
    template = candidate["template"]
    # Use the measured axial repeat for every HCP vector with a c component.
    # The orientation model has legacy c/a defaults, so consulting only its
    # metric also biases c+a magnitudes. Keep reporting independent of graph
    # grouping; a change to the orientation model needs separate validation.
    if len(template) == 4 and template[3] != 0 and cascade is not None:
        params = cascade.get("lattice_params") or {}
        for value in (params.get("c"), cascade.get("lat_c")):
            try:
                measured_c = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(measured_c) and measured_c > 0:
                u, v, t, w = template
                if not (u or v or t):
                    return coeff * abs(w) * measured_c
                for a_value in (params.get('a'), cascade.get('lat_param'), getattr(cp, 'a', None)):
                    try:
                        measured_a = float(a_value)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(measured_a) and measured_a > 0:
                        basal_x = measured_a*(u-(v+t)/2)
                        basal_y = measured_a*math.sqrt(3)*(v-t)/2
                        return coeff * math.sqrt(basal_x**2+basal_y**2+(w*measured_c)**2)
    if cp is not None:
        vec = cp.direction_to_cartesian(template, normalize=False)
        return coeff * float(np.linalg.norm(vec))
    return coeff * float(np.linalg.norm(np.asarray(template, dtype=float)))


def infer_burgers(
    comp_lines,
    loop_points_coplanar,
    habit_plane_data,
    orient_full,
    cascade,
    cid=None,
    dissociation=None,
):
    """
    Infer Burgers vector type and magnitude from fused geometric signals.

    If `dissociation` is a dict with `is_dissociated=True`, the inference
    result is overridden to emit the Shockley-pair tag `2x 1/6<112>`
    instead of the scored single-Burgers candidate, and the confidence is
    boosted. The scoring loop still runs so the underlying scores remain
    recoverable via ``burgers_scores`` for debugging.
    """
    _ = loop_points_coplanar  # reserved for future geometric scoring extensions

    structure = get_structure(cascade, default="bcc")
    cp = get_current_crystal_physics(cascade)
    candidates = list(_candidate_table(structure))
    if not candidates:
        return {}

    family = _family_from_indices(orient_full)
    if structure == "fcc":
        candidates = [c for c in candidates if c.get("direction_family") == family] or candidates
    elif structure == "bcc":
        candidates = [c for c in candidates if c.get("direction_family") == family] or candidates
    elif structure == "hcp":
        candidates = [c for c in candidates if c.get("direction_family") == family] or candidates

    # A one-layer platelet constrains the normal component of b. The
    # measured <100> line is a dumbbell axis and supplies no tangential jump.
    matter_ambiguous = (structure == "fcc" and family == "100"
                        and _habit_family(habit_plane_data) == "{111}")
    if matter_ambiguous and not (isinstance(dissociation, dict) and dissociation.get("is_dissociated")):
        return {
            "burgers_type": "undetermined",
            "burgers_method": "matter_balance",
            "burgers_candidates": ["1/3<111>", "1/2<110>"],
            "burgers_note": "Both a normal Frank and an inclined perfect vector conserve matter on {111}.",
            "line_axis_indices": np.asarray(orient_full, int).tolist(),
        }
    if matter_ambiguous:
        candidates = [c for c in _candidate_table(structure) if c["type"] in ("1/3<111>", "1/2<110>")]

    dir_unit = None
    if orient_full is not None:
        if cp is not None:
            try:
                dir_unit = cp.direction_to_cartesian(orient_full, normalize=True)
            except Exception:
                dir_unit = _normalize(orient_full)
        else:
            dir_unit = _normalize(orient_full)

    habit_family = _habit_family(habit_plane_data)
    count_mode = _count_mode(comp_lines)
    # Count signal is informative only when multiple defects stack per line (mode >= 2).
    # For mode == 1 (the common case), a single extra atom per line is consistent with
    # any Burgers coefficient, so we mark count evidence inactive.
    if count_mode >= 2:
        coeff_from_count = 1.0 / (count_mode * 2.0)
        count_active_global = True
    else:
        coeff_from_count = None
        count_active_global = False
    # Displacement estimator is currently too noisy on real data (projected atomic
    # separations along the line direction are small multiples of a0 and do not
    # reliably quantize to Burgers fractions). Disabled until a better estimator
    # using the full displacement field / closure integral is implemented.
    coeff_from_disp = None
    _ = _displacement_coeff_estimate  # keep symbol reachable for future use

    # Per-signal weights. Inactive signals are dropped and the remaining weights are
    # renormalized so that loops with fewer available signals are not penalized.
    w_dir, w_plane, w_count, w_disp = 0.35, 0.25, 0.10, 0.20
    ranked = []
    for cand in candidates:
        ccoef = float(cand["coeff"])
        s_dir = _direction_score(cand, family)  # always active
        s_plane, plane_active = _plane_score(cand, habit_family)
        if count_active_global:
            s_count, count_active = _coeff_score(ccoef, coeff_from_count, scale=0.10)
        else:
            s_count, count_active = 0.5, False
        s_disp, disp_active = _coeff_score(ccoef, coeff_from_disp, scale=0.18)

        num = w_dir * s_dir
        den = w_dir
        if plane_active:
            num += w_plane * s_plane
            den += w_plane
        if count_active:
            num += w_count * s_count
            den += w_count
        if disp_active:
            num += w_disp * s_disp
            den += w_disp
        score = num / den if den > 0 else 0.0
        ranked.append((score, cand, {
            "dir": s_dir,
            "plane": s_plane if plane_active else None,
            "count": s_count if count_active else None,
            "disp": s_disp if disp_active else None,
        }))

    ranked.sort(key=lambda x: x[0], reverse=True)
    best_score, best, best_parts = ranked[0]
    second = ranked[1][0] if len(ranked) > 1 else 0.0
    confidence = max(0.0, min(1.0, 0.7 * best_score + 0.3 * max(0.0, best_score - second)))

    # --- Shockley-pair override --------------------------------------------
    # When the dissociation detector has flagged this loop as a dissociated
    # Shockley pair, replace the single-Burgers classification with the pair
    # tag 2x 1/6<112>. The magnitude is the sum of the two partial moduli
    # (|⅙<112>|·a₀ each), and the confidence is lifted a notch so downstream
    # filtering treats the override as a strong signal.
    if isinstance(dissociation, dict) and dissociation.get("is_dissociated"):
        # Magnitude of a single ⅙<112> partial: |⅙<112>| · a₀ = √6 / 6 · a₀
        a0 = 1.0
        if cp is not None:
            try:
                a0 = float(getattr(cp, "lat_param", 1.0))
            except Exception:
                a0 = 1.0
        partial_mag = (math.sqrt(6) / 6.0) * a0
        pair_mag = 2.0 * partial_mag
        trigger = dissociation.get("decision_trace", {}).get("trigger", "")
        # Confidence bump: strongest when all 3 signals lined up; degraded-mode
        # positives get a smaller bump.
        if "strong112_planar" in trigger or "ribbon+planar" in trigger:
            conf_out = min(1.0, max(confidence + 0.25, 0.90))
        elif "nonplanar" in trigger or "degraded" in trigger:
            conf_out = min(1.0, max(confidence + 0.10, 0.75))
        else:
            conf_out = min(1.0, confidence + 0.15)
        return {
            "burgers_type": "2x 1/6<112>",
            "burgers_coeff": 1.0 / 6.0,
            "burgers_magnitude": pair_mag,
            "burgers_confidence": float(conf_out),
            "burgers_method": "shockley_pair",
            "burgers_dissociated": True,
            "burgers_partials": dissociation.get("partial_directions", []),
            "burgers_scores": best_parts,
            "burgers_fallback_type": best["type"],
            "burgers_fallback_coeff": float(best["coeff"]),
        }

    out = {
        "burgers_type": best["type"],
        "burgers_coeff": float(best["coeff"]),
        "burgers_magnitude": _magnitude_for_candidate(best, cp, cascade),
        "burgers_confidence": float(confidence),
        "burgers_method": "hybrid_fused",
        "burgers_scores": best_parts,
    }
    return out
