"""
High-level analysis entry points with explicit stage names.

This module separates:
1) ML/metadata enrichment (AnuVikar `enrich_cascades`)
2) dislocation-loop characterization (SAVI `bhransha_vivechan`)
"""

import io
import logging
import contextlib

from .interface import bhransha_vivechan as _bhransha_vivechan
from .migrate import detect_version, migrate_one

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _capture_stdout():
    """Capture stdout and return captured text."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield buf

# Show migration warning at most once per session when called in a loop
_migration_warning_count = 0
_MIGRATION_WARN_LIMIT = 1


def bhransha_vivechan(cascade, **kwargs):
    """Run SAVI dislocation-loop characterization for one cascade.

    Pass ``composite_plane="basal"`` to draw HCP interstitial and vacancy
    composites on (0001); the default ``"fitted"`` uses their fitted planes.
    """
    global _migration_warning_count
    if detect_version(cascade) < "1.0":
        quiet = _migration_warning_count >= _MIGRATION_WARN_LIMIT
        if not quiet:
            _migration_warning_count += 1
        cascade = migrate_one(cascade, _quiet=quiet)
    return _bhransha_vivechan(cascade, **kwargs)


def run_ml_stage(
    cascades,
    *,
    isInit=True,
    isAddClusterComparison=False,
    isAddClassification=True,
    isAddDefectRepr=True,
    classification_method="standard",
    classification_low_memory=False,
    cache_line_data=False,
    classification_backend="standard",
    strict=True,
    verbose=False,
):
    """
    Run AnuVikar ML/feature enrichment.

    Args:
        cascades: Single cascade dict or list of cascades.
        cache_line_data: Cache per-cluster line-data for reuse by bhransha_vivechan.
        classification_backend: Backend for cookLineAttrs ('standard', 'fast', 'fast2', etc.)
        strict: If False, silently skip when `pysrc.cascade_ml` is unavailable.
        verbose: If True, show cascade_ml's internal print output. Default False (quiet).
    """
    try:
        from pysrc.cascade_ml import enrich_cascades
    except ImportError:
        if strict:
            raise
        return cascades

    is_single = isinstance(cascades, dict)
    cascade_list = [cascades] if is_single else cascades
    n_legacy = sum(1 for c in cascade_list if detect_version(c) < "1.0")
    if n_legacy:
        logger.warning(
            "%d cascade(s) need migration in run_ml_stage. Auto-migrating to v1.0.",
            n_legacy,
        )
    cascade_list = [migrate_one(c, _quiet=True) for c in cascade_list]

    def _do_enrich():
        return enrich_cascades(
            cascade_list,
            isInit=isInit,
            isAddClusterComparison=isAddClusterComparison,
            isAddClassification=isAddClassification,
            isAddDefectRepr=isAddDefectRepr,
            classification_method=classification_method,
            classification_low_memory=classification_low_memory,
            cache_line_data=cache_line_data,
            classification_backend=classification_backend,
        )

    if verbose:
        enriched = _do_enrich()
    else:
        with _capture_stdout():
            enriched = _do_enrich()

    return enriched[0] if is_single else enriched


def vivechana_pravaha(
    cascade,
    *,
    enable_ml_stage=True,
    enable_dislocation_stage=True,
    dislocations_only=False,
    ml_kwargs=None,
    dislocation_kwargs=None,
    strict_ml=True,
    classification_backend="standard",
):
    """
    Run selected pipeline stages on one cascade.

    `dislocations_only=True` forces:
      - enable_ml_stage=False
      - enable_dislocation_stage=True

    Args:
        dislocation_kwargs: Options passed to bhransha_vivechan, including
            ``composite_plane="fitted"`` (default) or ``"basal"`` for HCP composites.
        classification_backend: Backend for classification neighborhood
            construction ('standard', 'fast', 'fast2', 'gpu', 'cuda').
    """
    if dislocations_only:
        enable_ml_stage = False
        enable_dislocation_stage = True

    if enable_ml_stage:
        ml_kwargs = dict(ml_kwargs or {})
        if enable_dislocation_stage:
            # Classification will be done in bhransha_vivechan, skip in ML stage
            ml_kwargs.setdefault('isAddClassification', False)
        ml_kwargs.setdefault('classification_backend', classification_backend)
        cascade = run_ml_stage(
            cascade,
            strict=strict_ml,
            **ml_kwargs,
        )

    if enable_dislocation_stage:
        dk = dict(dislocation_kwargs or {})
        dk.setdefault('classification_backend', classification_backend)
        cascade = bhransha_vivechan(cascade, **dk)

    return cascade
