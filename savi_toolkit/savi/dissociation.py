"""Shockley-partial dissociation detection for FCC dislocation loops.

In FCC metals, a perfect ½⟨110⟩{111} dislocation almost always dissociates
into two ⅙⟨112⟩ Shockley partials bounded by an intrinsic stacking-fault
(SF) ribbon. SAVI's line-of-triads pipeline classifies the whole object as
a single ½⟨110⟩ by default; this module provides a rule-based detector that
re-flags dissociated objects based on three signatures extracted from the
existing cascade data — no re-extraction from the raw XYZ is required.

Signatures
----------

M1  r_thresh      = n_linesT / n_lines               — SF ribbon ratio
M2  family_mix    = {n_families, dom_fraction,       — line-direction diversity
                     has_<112>}                        (partials carry <112>)
M3  planarity     = λ₃ / λ₁                          — thin planar ribbon

Decision rule (tunable via module constants at the top of the file)

    is_dissociated := r_thresh ≥ R_THRESH_MIN
                  AND (has_112 OR n_fams ≥ N_FAMS_MIN_WITHOUT_112)
                  AND planarity ≤ PLANARITY_MAX

The defaults below were calibrated against the natural positive class
(clusters 383, 531, 682 in `fcc_pos50_savi.pickle` — mixed families with
many threshold-displaced atoms) and the negative class (clusters 619, 581,
etc. — uniform <110> with no threshold atoms). They are conservative: a
missing signal produces `is_dissociated=False` rather than a tentative
positive, which keeps the false-positive rate low.

If the threshold-atom stream is empty for a cluster (the "degraded" mode),
the detector still reports the M3 shape metric but will not flip
`is_dissociated` on shape alone, since elongated ½⟨110⟩ loops can look
planar too. Degraded mode is recorded in the returned dict so the caller
can decide how to treat the result.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from numpy.linalg import eigh


# --- Tunable decision thresholds -------------------------------------------

# Ratio of threshold-displaced line entries to regular-triad line entries
# required before the ribbon signal is considered present. Calibrated from
# clusters 383/531/682 which have r_thresh ≥ 1.0.
R_THRESH_MIN: float = 0.30

# Planarity: the loop must be near-planar (λ₃/λ₁ small) to be considered a
# dissociated pair. Pure single ½⟨110⟩ loops in fcc_pos50 run as high as
# 0.30; dissociated candidates are < 0.08.
PLANARITY_MAX: float = 0.15

# Number of distinct <uvw> families in the line list required to flag as
# dissociated when the explicit <112> family is absent. Dissociated loops
# show ≥3 families; simple ½⟨110⟩ shows exactly 1.
N_FAMS_MIN_WITHOUT_112: int = 3

# Minimum fraction of <112>-family lines to treat the loop as a "strong
# <112> positive" (then we don't need the extra heterogeneity check).
F_112_STRONG: float = 0.25


# --- Family labeling -------------------------------------------------------

_FAMILY_KEYS = {
    (0, 1, 1): "110",
    (1, 1, 2): "112",
    (1, 1, 1): "111",
    (1, 2, 2): "221",
    (0, 0, 1): "100",
    (0, 1, 2): "120",
}


def _family_of(type_signed) -> str:
    """Return the crystallographic family string for a (possibly signed) triad."""
    if type_signed is None:
        return "?"
    try:
        key = tuple(sorted(abs(int(round(float(x)))) for x in type_signed))
    except Exception:
        return "?"
    return _FAMILY_KEYS.get(key, "?")


# --- Coordinate helpers ----------------------------------------------------

def _line_midpoint(line: dict) -> Optional[np.ndarray]:
    """Return the 3-vector midpoint of a line object, or None if unavailable."""
    eq = line.get("eq") if isinstance(line, dict) else None
    if eq is None:
        return None
    try:
        pts = eq.points()
        p1 = np.asarray(pts[0].r, dtype=float)
        p2 = np.asarray(pts[1].r, dtype=float)
    except Exception:
        return None
    return 0.5 * (p1 + p2)


def _collect_midpoints(lines: Sequence[dict]) -> np.ndarray:
    """Extract midpoints for a list of lines; returns (n,3) array."""
    pts: List[np.ndarray] = []
    for ln in lines or []:
        mp = _line_midpoint(ln)
        if mp is not None and np.all(np.isfinite(mp)):
            pts.append(mp)
    if not pts:
        return np.zeros((0, 3))
    return np.asarray(pts)


# --- Metric computation ----------------------------------------------------

def _family_histogram(lines: Sequence[dict]) -> Dict[str, int]:
    """Count line families across a list of line dicts (using forceAlign)."""
    fams: Dict[str, int] = {}
    for ln in lines or []:
        if not isinstance(ln, dict):
            continue
        ts = ln.get("forceAlign", {}).get("typeSigned") if isinstance(ln.get("forceAlign"), dict) else None
        fam = _family_of(ts)
        fams[fam] = fams.get(fam, 0) + 1
    return fams


def _planarity_metrics(points: np.ndarray) -> Dict[str, Any]:
    """PCA on a point cloud — return eigenvalues, aspect ratios, basis."""
    n = len(points)
    if n < 3:
        return {
            "n": n,
            "eigvals": None,
            "aspect_12": None,
            "aspect_13": None,
            "normal": None,
            "in_plane_basis": None,
            "centroid": None,
        }
    centroid = points.mean(0)
    q = points - centroid
    cov = (q.T @ q) / max(n - 1, 1)
    ev, eU = eigh(cov)
    order = np.argsort(ev)[::-1]
    ev = ev[order]
    eU = eU[:, order]
    aspect_12 = float(ev[1] / max(ev[0], 1e-12))
    aspect_13 = float(ev[2] / max(ev[0], 1e-12))
    return {
        "n": n,
        "eigvals": ev.tolist(),
        "aspect_12": aspect_12,
        "aspect_13": aspect_13,
        "normal": eU[:, 2].tolist(),
        "in_plane_basis": eU[:, :2].tolist(),
        "centroid": centroid.tolist(),
    }


def _ribbon_width(points: np.ndarray, basis: Optional[np.ndarray]) -> Optional[float]:
    """Approximate SF ribbon width as the perpendicular-in-plane extent.

    Projects `points` onto the secondary in-plane axis (the second-largest
    PCA eigenvector) and returns the max-min spread.
    """
    if len(points) < 2 or basis is None:
        return None
    basis = np.asarray(basis)
    centered = points - points.mean(0)
    proj = centered @ basis
    if proj.shape[1] < 2:
        return None
    sec = proj[:, 1]
    return float(sec.max() - sec.min())


# --- Public entry point ----------------------------------------------------

def detect_shockley_pair(
    comp_lines: Sequence[dict],
    comp_lines_T: Sequence[dict],
    *,
    habit_plane_data: Optional[dict] = None,
    structure: str = "fcc",
) -> Dict[str, Any]:
    """Detect whether a loop is a dissociated ½⟨110⟩ → 2× ⅙⟨112⟩ Shockley pair.

    Parameters
    ----------
    comp_lines
        Regular (triad) lines belonging to the component, each a dict with
        `forceAlign.typeSigned` and `eq` (a savi.geo.Line).
    comp_lines_T
        Threshold-displaced "pair" lines (n_linesT entries from the cascade).
        Pass [] if none are available — the detector will report a degraded
        result and will not flip the classification on shape alone.
    habit_plane_data
        Optional habit-plane dict from the main pipeline. Unused for now but
        accepted for future extensions.
    structure
        Lattice structure. Only "fcc" triggers detection; other structures
        always return `is_dissociated=False`.

    Returns
    -------
    dict
        {
          'is_dissociated':         bool,
          'mode':                   'full' | 'degraded',
          'metrics': {
              'r_thresh':           float,
              'n_lines':            int,
              'n_linesT':           int,
              'families':           {fam: count},
              'dominant_family':    str,
              'dom_fraction':       float,
              'n_fams':             int,
              'has_112':            bool,
              'fraction_112':       float,
              'planarity':          {eigvals, aspect_12, aspect_13, normal, ...},
          },
          'ribbon_width':           float | None,
          'partial_directions':     [],   # filled only when is_dissociated
          'decision_trace': {
              'rule':               str,
              'trigger':            str,   # which clause fired
          },
        }
    """
    del habit_plane_data  # reserved for future per-plane checks

    result: Dict[str, Any] = {
        "is_dissociated": False,
        "mode": "full" if comp_lines_T else "degraded",
        "metrics": {},
        "ribbon_width": None,
        "partial_directions": [],
        "decision_trace": {"rule": "", "trigger": "none"},
    }

    if structure != "fcc":
        result["decision_trace"]["trigger"] = "non-fcc"
        return result

    n_lines = int(len(comp_lines or []))
    n_T = int(len(comp_lines_T or []))
    if n_lines == 0:
        result["decision_trace"]["trigger"] = "empty-lines"
        return result

    # M1 — threshold ratio
    r_thresh = n_T / n_lines if n_lines > 0 else 0.0

    # M2 — family mix over regular lines (threshold lines are often unmatched)
    fams = _family_histogram(comp_lines)
    total_fam = sum(fams.values())
    dominant = max(fams, key=fams.get) if fams else "?"
    dom_fraction = fams.get(dominant, 0) / max(total_fam, 1)
    n_fams_present = len([f for f in fams.values() if f > 0])
    has_112 = fams.get("112", 0) > 0
    f_112 = fams.get("112", 0) / max(total_fam, 1)

    # M3 — planarity on the combined (regular + threshold) midpoint cloud.
    # Threshold lines often carry the SF-ribbon atoms; combining them gives the
    # most accurate picture of the defect extent.
    reg_pts = _collect_midpoints(comp_lines)
    T_pts = _collect_midpoints(comp_lines_T)
    if len(T_pts):
        all_pts = np.vstack([reg_pts, T_pts])
    else:
        all_pts = reg_pts
    planarity = _planarity_metrics(all_pts)
    ribbon_w = _ribbon_width(all_pts, planarity.get("in_plane_basis"))

    metrics = {
        "r_thresh": r_thresh,
        "n_lines": n_lines,
        "n_linesT": n_T,
        "families": dict(fams),
        "dominant_family": dominant,
        "dom_fraction": dom_fraction,
        "n_fams": n_fams_present,
        "has_112": has_112,
        "fraction_112": f_112,
        "planarity": planarity,
    }
    result["metrics"] = metrics
    result["ribbon_width"] = ribbon_w

    # --- Decision rule ----------------------------------------------------
    aspect_13 = planarity.get("aspect_13")
    planar_ok = aspect_13 is not None and aspect_13 <= PLANARITY_MAX
    thresh_ok = r_thresh >= R_THRESH_MIN
    family_ok = has_112 or (n_fams_present >= N_FAMS_MIN_WITHOUT_112)
    strong_112 = f_112 >= F_112_STRONG

    trace_parts = []
    trace_parts.append(f"r_thresh={r_thresh:.2f}/{R_THRESH_MIN}")
    trace_parts.append(f"planarity={aspect_13:.3f}/{PLANARITY_MAX}" if aspect_13 is not None else "planarity=None")
    trace_parts.append(f"n_fams={n_fams_present}")
    trace_parts.append(f"has_112={has_112}")
    trace_parts.append(f"f_112={f_112:.2f}")
    rule_str = " ; ".join(trace_parts)
    result["decision_trace"]["rule"] = rule_str

    if result["mode"] == "degraded":
        # Shape-only positives are unreliable — require very strong shape+family.
        if planar_ok and strong_112 and aspect_13 is not None and aspect_13 < 0.08:
            result["is_dissociated"] = True
            result["decision_trace"]["trigger"] = "degraded_strong_112_planar"
        else:
            result["decision_trace"]["trigger"] = "degraded_no_decision"
    else:
        if thresh_ok and planar_ok and family_ok:
            result["is_dissociated"] = True
            if strong_112:
                result["decision_trace"]["trigger"] = "ribbon+planar+strong112"
            elif has_112:
                result["decision_trace"]["trigger"] = "ribbon+planar+112"
            else:
                result["decision_trace"]["trigger"] = "ribbon+planar+heterogeneous"
        elif thresh_ok and strong_112:
            # Strong family evidence without planarity — still a positive, but
            # we mark it tentative via a trace marker. Confidence comes from
            # the caller (infer_burgers) interpreting the trigger string.
            result["is_dissociated"] = True
            result["decision_trace"]["trigger"] = "ribbon+strong112_nonplanar"
        else:
            if not thresh_ok:
                result["decision_trace"]["trigger"] = "fail_r_thresh"
            elif not planar_ok:
                result["decision_trace"]["trigger"] = "fail_planarity"
            else:
                result["decision_trace"]["trigger"] = "fail_family"

    if result["is_dissociated"]:
        # Record the actual <112> variant directions seen, for downstream use.
        variants = Counter()
        for ln in comp_lines:
            if not isinstance(ln, dict):
                continue
            fa = ln.get("forceAlign", {})
            if not isinstance(fa, dict):
                continue
            if _family_of(fa.get("typeSigned")) != "112":
                continue
            ts = tuple(int(round(float(x))) for x in fa.get("typeSigned", (0, 0, 0)))
            variants[ts] += 1
        result["partial_directions"] = [list(k) for k, _ in variants.most_common()]

    return result


def _cluster_lines_for(cascade: dict, cid):
    """Pull the per-cluster {lines, linesT} dict out of cascade['lines'],
    tolerating int-vs-str keys."""
    top = cascade.get("lines") or {}
    if cid in top:
        return top[cid]
    s = str(cid)
    if s in top:
        return top[s]
    try:
        return top[int(cid)]
    except (KeyError, ValueError, TypeError):
        return None


def annotate_cascade_dissociation(cascade: dict) -> dict:
    """Run the Shockley-pair detector on every loop of an FCC cascade in place.

    Attaches ``loop['dissociation_analysis']`` to each loop dict (matching the
    old in-line contract and the external post-processor). Non-FCC cascades are
    left untouched. Returns ``{'structure', 'n_total', 'n_dissociated'}``.

    This is the single shared entry point used by both the pipeline
    (``process_and_visualize.py`` / ``savi.easy`` with ``detect_partials=True``)
    and ``scripts/postprocess_dissociation.py``.
    """
    structure = str(cascade.get("structure", "") or "").lower()
    if structure != "fcc":
        return {"structure": structure, "n_total": 0, "n_dissociated": 0}

    loops = cascade.get("loops") or {}
    n_total = n_tagged = 0
    for cid, lp_list in loops.items():
        if not lp_list:
            continue
        cluster_lines = _cluster_lines_for(cascade, cid)
        if isinstance(cluster_lines, dict):
            reg = cluster_lines.get("lines", []) or []
            lnT = cluster_lines.get("linesT", []) or []
        else:
            reg, lnT = [], []
        for lp in (lp_list if isinstance(lp_list, list) else [lp_list]):
            da = detect_shockley_pair(
                comp_lines=reg, comp_lines_T=lnT,
                habit_plane_data=lp.get("habit_plane"), structure="fcc",
            )
            lp["dissociation_analysis"] = da
            n_total += 1
            if da.get("is_dissociated"):
                n_tagged += 1

    cascade["dissociation_summary"] = {"n_total": n_total, "n_dissociated": n_tagged}
    return {"structure": "fcc", "n_total": n_total, "n_dissociated": n_tagged}
