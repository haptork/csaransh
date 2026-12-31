"""
High-level API for SAVI cascade analysis.

Two entry points:
  - process_json()  — analyse pre-processed JSON/pickle (no C++ needed)
  - process_xyz()   — full pipeline from XYZ via AnuVikar C++ library
"""
from .contour_geometry import LOOP_ALPHA, LOOP_INFLATION
import logging
import os

import json
import pickle
from pathlib import Path


logger = logging.getLogger(__name__)

# Options of the HCP atom re-read path removed in WP 8 (kept on the old branches).
# Rejected explicitly so that an old call cannot silently run without them.
_REMOVED_HCP_KWARGS = ('reconstruct_hcp_c', 'reassign_hcp_rows', 'collective_hcp_c',
                       'hcp_row_direction', 'hcp_column_assignment', 'hcp_component_columns',
                       'hcp_displacement_axis')


def _hcp_reconstruction_options(kwargs, records=()):
    """Keep the ideal-site graph as the sole report, including on replay."""
    mode = os.environ.get('SAVI_HCP_PARTIAL_DRAW')
    direct = kwargs.pop('hcp_direct', False) or mode == 'direct'
    sites = kwargs.pop('hcp_sites', False) or mode == 'sites'
    if direct and sites:
        raise ValueError("Select only one HCP reconstruction method")
    stored = []
    if records:
        from .hcp_partial_network import has_site_measurement
        stored = [has_site_measurement(row) for row in records]
    if any(stored):
        if not all(stored):
            raise ValueError("Replay HCP site records separately from other measurements")
        if direct:
            raise ValueError("A site reconstruction cannot be replayed as an HD-006 measurement")
        sites = True
    detect = bool(kwargs.pop('detect_partials', sites))
    if sites and not detect:
        raise ValueError("hcp_sites requires the partial network report")
    perfect = _hcp_perfect_mode(kwargs.pop('hcp_perfect', None), detect)
    return detect, perfect, direct, sites


def _hcp_perfect_mode(value, detect_partials):
    """The HCP perfect-mode sub-mode of a run (HD-005), stored as cascade['hcp_perfect_mode'] and read by
    savi.hcp_rim.parent_rule: 'strict' (default; a loop read in one-layer pieces is reported as its parent loop) or
    'dissociated' (the partial loops it has split into are reported, each carrying the parent they add up to).
    Partial mode has no sub-mode yet and keeps the rule before HD-003 ('v25'). Other structures ignore it."""
    from .hcp_rim import PERFECT_MODES
    if detect_partials:
        if value not in (None, 'v25'):
            raise ValueError("hcp_perfect is a sub-mode of perfect mode; it cannot be combined with detect_partials=True")
        return 'v25'
    value = 'strict' if value is None else str(value)
    if value not in PERFECT_MODES + ('v25',):
        raise ValueError(f"hcp_perfect={value!r}: expected 'strict' or 'dissociated'")
    return value

def process_json(json_path, output_dir=None, visualize=True, **kwargs):
    """Process pre-processed JSON/pickle cascade data.

    Args:
        json_path: Path to a JSON or pickle file containing cascade list.
        output_dir: Where to write outputs (default: same dir as input).
        visualize: True / 'all' / 'count-5' / 'none' / int for HTML viz.
        cascade_limit: Optional int to process only first N cascades.
        **kwargs: Forwarded to dislocation analysis (method, alpha_value, limit, …).
            Stage controls:
              - dislocations_only: run dislocation analysis only (skip ML enrichment)
              - run_ml_enrichment: bool, default True
              - run_dislocation_analysis: bool, default True
              - hcp_sites: Require an ideal-site network. Enables partial mode.
              - hcp_direct: Require a record acquired with direct displacement reconstruction.
              - hcp_perfect: 'strict' (default) or 'dissociated'. HCP perfect mode only (HD-005). A loop
                that is read in one-layer pieces is reported as its parent loop ('strict') or as the partial
                loops it has split into, each carrying that parent ('dissociated').

    Returns:
        list of processed cascade dicts.
    """
    from .analysis import (
        bhransha_vivechan,
        run_ml_stage,
    )
    from .coord_labels import label_cascade_coordinates
    from .cascade_visualization import plot_cascade as plotCascadeMorphology
    from .utils import parse_indices
    from .migrate import load_and_migrate

    json_path = Path(json_path).resolve()
    if not json_path.exists():
        raise FileNotFoundError(f"Input file not found: {json_path}")

    if output_dir is None:
        output_dir = json_path.parent
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data (auto-migrates v0 and saves back)
    cascades = load_and_migrate(json_path)
    if json_path.suffix == '.json':
        # The private cache contains live line equations and integer site keys.
        # JSON serializes these as strings. Rebuild it from the saved field.
        for cascade in cascades:
            cascade.pop('_savi_stage_cache', None)

    # Extract cascade_limit before forwarding other kwargs
    cascade_limit = kwargs.pop('cascade_limit', None)
    dislocations_only = bool(kwargs.pop('dislocations_only', False))
    strict_ml = bool(kwargs.pop('strict_ml_enrichment', False))
    ml_enrichment_kwargs = kwargs.pop('ml_enrichment_kwargs', None) or {}
    classification_backend = kwargs.pop('classification_backend', 'fast2')
    run_ml_enrichment_stage, run_dislocation_stage = _resolve_stage_flags(
        kwargs, dislocations_only=dislocations_only
    )

    # FCC partial (Shockley) dissociation — opt-in; default is perfect loops only.
    fcc_vacancy_frank = kwargs.pop('fcc_vacancy_frank', 'jump')

    if cascade_limit is not None:
        cascades = cascades[:cascade_limit]
    detect_partials, hcp_perfect, direct, sites = _hcp_reconstruction_options(kwargs, cascades)

    # Default process params
    process_params = dict(
        method='fast2', isPlotData=True, alpha_value=LOOP_ALPHA,
        inflation_factor=LOOP_INFLATION, color_segments_by_character=True,
        classification_backend=classification_backend,
    )
    process_params.update(kwargs)

    for cascade in cascades:
        if sites:
            from .hcp_site_network import validate
            if str(cascade.get('structure', '')).lower() != 'hcp':
                raise ValueError("hcp_sites requires HCP input")
            validate(cascade)
        elif (direct or 'hcp_direct' in cascade) and str(cascade.get('structure', '')).lower() == 'hcp':
            from .hcp_direct_field import validate
            validate(cascade)

    if run_ml_enrichment_stage:
        ml_kwargs = dict(ml_enrichment_kwargs)
        if run_dislocation_stage:
            # Classification will be done in bhransha_vivechan, skip in ML stage
            ml_kwargs.setdefault('isAddClassification', False)
        else:
            ml_kwargs.setdefault('isAddClassification', True)
        add_classification = bool(ml_kwargs.pop('isAddClassification'))
        ml_kwargs.setdefault('classification_backend', classification_backend)
        cascades = run_ml_stage(
            cascades,
            strict=strict_ml,
            isInit=True,
            isAddClusterComparison=False,
            isAddClassification=add_classification,
            **ml_kwargs,
        )

    # Determine visualisation indices
    vis_str = _normalise_vis(visualize, len(cascades))
    vis_indices = parse_indices(vis_str, len(cascades))
    if vis_indices:
        vis_dir = output_dir / 'visualizations'
        vis_dir.mkdir(parents=True, exist_ok=True)

    processed = []
    for i, cascade in enumerate(cascades):
        logger.info(f"Processing cascade {i+1}/{len(cascades)}…")
        if run_dislocation_stage:
            # a loop split into partial loops: the parent loop in perfect mode, the partial loops in partial mode
            cascade['hcp_dissociated_as'] = 'partials' if detect_partials else 'parent'
            cascade['hcp_perfect_mode'] = hcp_perfect
            cascade = bhransha_vivechan(cascade, **process_params)
        cascade = label_cascade_coordinates(cascade)
        if fcc_vacancy_frank != 'off' and 'frank_jump' in cascade and run_dislocation_stage:
            from .fcc_vacancy_frank import attach_vacancy_frank
            attach_vacancy_frank(cascade, alpha_value=process_params.get('alpha_value'),
                                 inflation_factor=process_params.get('inflation_factor', LOOP_INFLATION))
        if detect_partials and str(cascade.get('structure', '')).lower() == 'fcc':
            from .dissociation import annotate_cascade_dissociation
            annotate_cascade_dissociation(cascade)
            if 'fault_patches' in cascade and run_dislocation_stage:
                from .shockley_faults import attach_shockley_faults
                attach_shockley_faults(cascade, alpha_value=process_params.get('alpha_value'),
                                       inflation_factor=process_params.get('inflation_factor', LOOP_INFLATION))
            if 'fault_jumps' in cascade and run_dislocation_stage:
                from .rim_fault import attach_rim_fault_content
                attach_rim_fault_content(cascade)
            # A record made without the fault stream (a perfect-only run) holds nothing the
            # partial stages can measure. Nothing here opens the atom file: say so in the
            # record; the frame gets its partials from process_xyz(detect_partials=True).
            missing = [k for k in ('fault_patches', 'fault_jumps') if k not in cascade]
            if missing:
                cascade['fcc_partial_record'] = dict(status='not_evaluated_cached_record', missing=missing,
                                                     needs='process_xyz(detect_partials=True) on the frame')
                logger.warning(f"  FCC partials not evaluated: the stored record has no {', '.join(missing)}; "
                               "process the frame again from its atom file with detect_partials=True.")
            else:
                cascade.pop('fcc_partial_record', None)
        elif str(cascade.get('structure', '')).lower() == 'hcp':
            if 'hcp_parent_field' not in cascade:
                from .hcp_composite_field import parent_evidence
                cascade['hcp_parent_field'] = parent_evidence(cascade, cascade.get('hcp_partial_analysis'))
            if cascade.get('hcp_direct'):
                old, new = 'hcp_partial_lines', 'hcp_partial_analysis'
                if not detect_partials:
                    old, new = new, old
                if old in cascade:
                    cascade[new] = cascade.pop(old)
            elif not detect_partials:
                analysis = cascade.pop('hcp_partial_analysis', None)
                from .hcp_partial_network import keeps_lines
                if keeps_lines(cascade) and analysis and (analysis.get('branches') or analysis.get('traced_branches')):
                    # HD-005: the measured partial lines of the record stay, for the linked drawing of the
                    # dissociated loop (savi/hcp_partial_network.py), and under the drawing switch for strict
                    # perfect, which reports them where no parent loop is named. The perfect-mode reading of the
                    # contours does not use them.
                    cascade['hcp_partial_lines'] = dict(branches=analysis['branches'], source=analysis.get('source'),
                                                        traced_branches=analysis.get('traced_branches') or [])
                elif not keeps_lines(cascade):
                    cascade.pop('hcp_partial_lines', None)
            elif (cascade.get('hcp_partial_analysis') or {}).get('source') != 'anuvikar_all_single_sites':
                from .hcp_partial_runtime import analyze_hcp_partials
                analyze_hcp_partials(cascade)
            if detect_partials and not cascade.get('hcp_direct'):
                analysis = cascade['hcp_partial_analysis']
                winding = analysis.get('basal_parent_winding')
                if winding and winding['status'] == 'evaluated':
                    from .hcp_native_partials import _parent_winding
                    analysis['basal_parent_winding'] = _parent_winding(analysis)
                else:
                    analysis.setdefault('basal_parent_winding', dict(status='not_evaluated_cached_record', rims=[]))
                analysis.setdefault('axial_phase_scan', dict(status='not_evaluated_cached_record'))
                analysis.setdefault('prismatic_phase_scan', dict(status='not_evaluated_cached_record'))
                analysis.setdefault('basal_stacking', dict(status='not_evaluated_cached_record', patches=[]))
        if str(cascade.get('structure', '')).lower() == 'hcp':
            from .hcp_complexes import annotate_hcp_components
            annotate_hcp_components(cascade)
            from .hcp_composite_field import report_composites
            report_composites(cascade, detect_partials)
        processed.append(cascade)

        if i in vis_indices:
            cid = cascade.get('id', i)
            viz_path = vis_dir / f"cascade_{cid}_vis.html"
            fig = plotCascadeMorphology(cascade, show_bulk=True)
            if fig:
                fig.write_html(str(viz_path))
                logger.info(f"  → {viz_path.name}")

    logger.info(f"Done — {len(processed)} cascade(s) processed.")
    return processed


def process_xyz(xyz_path, material="W", output_dir=None, visualize=True, *,
                resolve_hcp_displacement=True, hcp_full_basal_scan=False, **kwargs):
    """Full pipeline: XYZ → AnuVikar C++ → SAVI analysis.

    Requires the AnuVikar C++ shared library to be built. The atom file is
    read once, by AnuVikar; every later stage works on AnuVikar's records.

    Args:
        xyz_path: Path to LAMMPS XYZ file.
        material: 'Zr', 'W', 'Fe', 'Cu', or a dict of custom params.
        output_dir: Where to write outputs.
        visualize: Same as process_json.
        hcp_sites: True reports only ideal-site displacement networks in HCP.
            Enables partial mode. Requires the AnuVikar site API.
        hcp_site_archive: New file for lossless local windows with hcp_sites=True.
            Use savi.hcp_site_archive.refit_site_windows for a fresh NumPy fit.
        hcp_direct: True selects direct displacement reconstruction in HCP (HD-006).
            Requires a rebuilt AnuVikar. Set anuvikar_lib to select its shared library.
        hcp_full_basal_scan: Acquire full basal spans from HCP coordinates in perfect-only
            mode. Defaults to False. Partial mode already acquires this evidence.
        resolve_hcp_displacement: Set False to disable HCP signed-support resolution.
        **kwargs: Forwarded to dislocation analysis.
            hcp_perfect='strict' (default) or 'dissociated': the sub-mode of HCP perfect mode
            (HD-005). A loop read in one-layer pieces is reported as its parent loop
            ('strict') or as the partial loops it has split into, each carrying that
            parent ('dissociated'). Not combined with detect_partials=True.
            aggregate_envelopes=True adds labelled projected/3D aggregate
            geometry with unresolved Burgers vectors; it does not count these
            envelopes as dislocation loops.
            detect_partials=True runs the existing FCC dissociation detector
            and, for FCC, requests AnuVikar's fault-patch stream: accepted
            patches become Shockley-fault records (ribbons of perfect loops
            or free 1/6<112> loops; see savi.shockley_faults). Stream
            settings: fault_threshold_factor, fault_tol_mag, fault_tol_deg,
            fault_min_units, ribbon_touch_nn; fault_patch_stream overrides.
            With the stream on, every 1/2<110> loop and every Frank loop
            also gets loop['glide_sides']: the fault content (A^2),
            length, equivalent width, partial vectors and state (ribbon /
            spread / compact) of its sides, measured from AnuVikar's raw
            fault_jumps; cascade['rim_junctions'] lists the lines where two
            fault strips meet, with their vector. Split interstitial Frank
            edges use the local stacking disregistry on their two fault planes.
            An unresolved interval has no assigned Burgers vector. The stored
            fcc_stacking_registry supplies these measurements on replay.
            At a two-strip junction, 'individual_bonds' means both faults
            have bonds of at least half a fault step at the same place and
            terminate there. resolved_points and resolved_length give the
            bond-supported stretch. A strip extending at least a third of
            its facing fault content past the line makes the proposed vector
            provisional. One developed strip alone can also give a
            provisional vector. Summed jumps can support an inferred family.
            The stacking registry can resolve the same vector at stations on
            the two faults without supplying bond-defined endpoints. Both
            inferred and provisional records stay outside the resolved counts.
            Three free sheets joined pairwise by resolved stair-rods can form
            a three_face record in cascade['fault_structures'], with a fitted
            apex, predicted base and counts of surviving enclosed defects.
            A vacancy Frank loop whose
            three faults close at an apex is listed in
            cascade['fault_tetrahedra'] (a stacking-fault tetrahedron: no
            Frank and no Shockley line), and a small vacancy sheet whose rim
            is split on all three inclined planes becomes a Frank loop.
            Fault strips of the raw jumps away from every loop contour are
            listed in cascade['free_fault_strips'] (see savi.rim_fault).
            For HCP AnuVikar measures, on the frame it read, the reciprocal-phase
            spans (basal 1/3<10-10>, axial c/2 and c/2+p, first-prism
            1/2<10-10>), basal I1/I2/E stacking and the single-site disregistry,
            on windows around its clustered defect records (no grid cap), and
            traces partials around mixed c+a rims using reciprocal atom-bond circuits.
            hcp_field_mode 'windows'
            (default) | 'whole_box'; hcp_alias_rule 'plane' (default) | 'line' |
            'off' (prismatic rim completion). Independent checks are available in pramana.
            HCP hcp_loop_analysis reports each associated composite envelope once.
            Perfect-only includes full-family contour assignments and supported
            full enclosures. Partial mode also names measured composite subtypes
            and reports corroborated open spans with their own signed vectors
            and endpoints in field_verified_partial_spans. These measurements
            use the native displacement field. Full basal tracks collected in partial
            mode carry directly verified open stretches in full_basal_spans, after
            overlap with measured geometry is removed. A saved field supports
            replay in either mode. Independent atom-path checks
            remain available after analysis. In partial mode basal_parent_winding reports enclosed
            c or c+a content around eligible basal defect populations. Samples
            and unresolved outcomes are retained for replay. The fitted radius
            locates the probes and does not measure dislocation length.
            Older libraries may lack this measurement.
            row_assignment: 'auto' (default) decides and applies the HCP
            row-consistent assignment inside AnuVikar (one read, one pass;
            provenance in cascade['row_assignment']). 'off' gives the plain
            nearest-site population.

    Returns:
        Processed cascade dict.
    """
    import sys

    removed = sorted(k for k in _REMOVED_HCP_KWARGS if k in kwargs)
    if removed:
        raise TypeError(f"process_xyz: {', '.join(removed)} removed with the legacy HCP "
                        "re-read path; HCP row assignment is row_assignment='auto' | 'off'")
    include_aggregate_envelopes = bool(kwargs.pop('aggregate_envelopes', False))
    row_assignment = kwargs.pop('row_assignment', None)
    row_assignment = 'auto' if row_assignment is None else str(row_assignment).lower()
    if row_assignment not in ('auto', 'off'):
        raise ValueError("row_assignment must be 'auto' or 'off'")

    # Try to find and add anuvikar to path if not already available
    try:
        from pysrc.cascade_processor import get_default_config
    except ImportError:
        # Try to locate anuvikar and savi directories
        savi_dir = Path(__file__).resolve().parent
        repo_root = savi_dir.parent
        anuvikar_dir = repo_root / "anuvikar"

        # Add savi first (for bare imports from anuvikar/pysrc)
        if str(savi_dir) not in sys.path:
            sys.path.insert(0, str(savi_dir))
        # Then add anuvikar
        if anuvikar_dir.exists() and str(anuvikar_dir) not in sys.path:
            sys.path.insert(0, str(anuvikar_dir))

        # Try import again
        try:
            from pysrc.cascade_processor import get_default_config
        except ImportError:
            raise ImportError(
                "AnuVikar Python bindings not found. "
                f"Tried looking in: {anuvikar_dir}\n"
                "Ensure the anuvikar package is on sys.path and the C++ "
                "shared library is built. See README for build instructions."
            )

    # Now import everything we need
    from pysrc.cascade_processor import (
        get_default_config, get_info_templates, process_xyz_file,
    )

    from .material_presets import get_preset
    from .analysis import (
        bhransha_vivechan,
        run_ml_stage,
    )
    from .coord_labels import label_cascade_coordinates
    from .cascade_visualization import plot_cascade as plotCascadeMorphology

    xyz_path = Path(xyz_path).resolve()
    if not xyz_path.exists():
        raise FileNotFoundError(f"XYZ file not found: {xyz_path}")

    if output_dir is None:
        output_dir = xyz_path.parent
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dislocations_only = bool(kwargs.pop('dislocations_only', False))
    strict_ml = bool(kwargs.pop('strict_ml_enrichment', True))
    ml_enrichment_kwargs = kwargs.pop('ml_enrichment_kwargs', None) or {}
    classification_backend = kwargs.pop('classification_backend', 'fast2')
    run_ml_enrichment_stage, run_dislocation_stage = _resolve_stage_flags(
        kwargs, dislocations_only=dislocations_only
    )

    # Material params
    if isinstance(material, dict):
        preset = material
    else:
        preset = get_preset(material)

    # AnuVikar config
    anuvikar_cfg = get_default_config()

    # FCC partial mode requests AnuVikar's fault-patch stream.
    detect_partials, hcp_perfect, direct, sites = _hcp_reconstruction_options(kwargs)
    site_archive = kwargs.pop('hcp_site_archive', None)
    if site_archive is not None:
        if not sites:
            raise ValueError("hcp_site_archive requires hcp_sites=True")
        if Path(site_archive).exists():
            raise FileExistsError(site_archive)
    fault_stream = kwargs.pop('fault_patch_stream', None)
    fault_keys = ('fault_threshold_factor', 'fault_tol_mag', 'fault_tol_deg', 'fault_min_units',
                  'fault_unit_mode', 'fault_require_opposite')
    fault_cfg = {k: kwargs.pop(k) for k in fault_keys if k in kwargs}
    ribbon_touch_nn = kwargs.pop('ribbon_touch_nn', None)
    kwargs.pop('hcp_phase_max_grid_points', None)  # former Python grid cap; the native field has none
    hcp_field_mode = kwargs.pop('hcp_field_mode', 'windows')
    # A basal half-period reading in the plane and along the normal of a
    # first-prism span of the same cluster ('plane', default) or on its line
    # ('line') is the horizontal rim of that prismatic loop.
    hcp_alias_rule = kwargs.pop('hcp_alias_rule', 'plane')
    if hcp_field_mode not in ('windows', 'whole_box') or hcp_alias_rule not in ('line', 'plane', 'off'):
        raise ValueError("hcp_field_mode must be 'windows'|'whole_box', hcp_alias_rule 'line'|'plane'|'off'")
    is_fcc = str(preset.get('structure', '')).lower() == 'fcc'
    if str(preset.get('structure', '')).lower() == 'hcp':
        anuvikar_cfg['hcp_capture_atoms'] = True
        anuvikar_cfg['hcp_capture_sites_only'] = False
        anuvikar_cfg['hcp_native_field'] = True
        grid_mode = 1 if hcp_field_mode == 'windows' else 2
        if direct or sites:
            if hcp_full_basal_scan or hcp_field_mode != 'windows':
                raise ValueError("Direct HCP displacement uses windows only, without phase scans")
            anuvikar_cfg['hcp_field_mode'] = 128
        elif detect_partials:
            anuvikar_cfg['hcp_field_mode'] = grid_mode | {'off': 0, 'line': 4, 'plane': 8}[hcp_alias_rule]
            # HD-005 (opt-in with the linked drawing): an atom window for the circuit tracer on every cluster, not
            # only where the rim contours read c+a (a library built before this bit ignores it)
            if os.environ.get('SAVI_HCP_PARTIAL_DRAW') == 'network':
                anuvikar_cfg['hcp_field_mode'] |= 64
        else:
            anuvikar_cfg['hcp_full_basal_scan'] = hcp_full_basal_scan
            anuvikar_cfg['hcp_field_mode'] = 16 | (grid_mode if hcp_full_basal_scan else 0)
    elif sites:
        raise ValueError("hcp_sites requires HCP input")
    if (detect_partials if fault_stream is None else bool(fault_stream)) and is_fcc:
        anuvikar_cfg['fault_patch_stream'] = True
        anuvikar_cfg.update(fault_cfg)
    # FCC vacancy Frank loops: AnuVikar measures the Frank jump across
    # single-sign sheets on its in-memory atoms ('jump', default); 'off' skips it.
    fcc_vacancy_frank = kwargs.pop('fcc_vacancy_frank', 'jump')
    frank_signs = kwargs.pop('frank_jump_signs', None)
    if is_fcc and fcc_vacancy_frank != 'off':
        anuvikar_cfg['frank_jump'] = True
        if frank_signs is not None:
            anuvikar_cfg['frank_jump_signs'] = int(frank_signs)

    # HCP row-consistent assignment inside AnuVikar.
    anuvikar_cfg['row_assignment'] = row_assignment
    row_keys = ('row_assign_t0', 'row_assign_link', 'row_assign_accept_deg', 'row_assign_apply_deg',
                'row_assign_min_pairs', 'row_assign_record_atoms', 'row_assign_targets',
                'row_assign_decision', 'row_assign_pair_deg', 'row_assign_patch_pairs')
    anuvikar_cfg.update({k: kwargs.pop(k) for k in row_keys if k in kwargs})

    # Update AnuVikar config from kwargs
    anuvikar_keys = [
        "only_defects", "find_distrib_around_pka", "find_cluster_features",
        "filter_zero_size_clusters", "ignore_boundary_defects",
        "add_threshold_interstitials", "safe_run_checks", "all_frames",
        "threshold_factor", "extra_defects_safety_factor"
    ]
    for k in anuvikar_keys:
        if k in kwargs:
            anuvikar_cfg[k] = kwargs.pop(k)

    # Keep an explicitly configured library (e.g. the benchmark runner).
    # Resolve the wrapper's stock relative path from the installed sources.
    if 'anuvikar_lib' in kwargs:
        lib = Path(kwargs.pop('anuvikar_lib')).resolve(strict=True)
        anuvikar_cfg['anuvikar_lib'] = str(lib)
    configured = anuvikar_cfg.get('anuvikar_lib')
    if configured in (None, './_build/libanuvikar_shared.so') or not Path(configured).is_file():
        _try_set_lib_path(anuvikar_cfg)

    info, extraInfo = get_info_templates()
    info.update({k: v for k, v in preset.items() if k != 'substrate'})
    info['xyz_file'] = str(xyz_path)
    extraInfo['substrate'] = preset.get('substrate', '')
    extraInfo['input_source'] = str(xyz_path)

    # Update info and extraInfo from kwargs
    info_keys = [
        "n_cells_x", "n_cells_y", "n_cells_z",
        "box_size_x", "box_size_y", "box_size_z",
        "lat_param", "lat_c", "ca_ratio", "origin_x", "origin_y", "origin_z", "origin_type",
        "temperature", "xyz_column_start", "frame_start", "frame_end", "frame_period"
    ]
    extra_info_keys = [
        "energy", "sim_time", "es", "has_pka",
        "pka_x", "pka_y", "pka_z", "pka_theta", "pka_phi",
        "tags", "potential", "author", "id"
    ]

    for k in info_keys:
        if k in kwargs:
            info[k] = kwargs.pop(k)

    for k in extra_info_keys:
        if k in kwargs:
            extraInfo[k] = kwargs.pop(k)

    logger.info(f"Processing {xyz_path.name} ({preset.get('structure', '?')})…")
    is_ok, cascade = process_xyz_file(info, extraInfo, anuvikar_cfg)
    if not is_ok:
        raise RuntimeError("AnuVikar processing failed.")

    native_lib = cascade.pop('_hcp_native_lib', None)
    native_field = cascade.pop('hcp_field', None)

    # Migrate C++ output (v0 camelCase keys) to v1.0 snake_case
    from .migrate import migrate_one
    cascade = migrate_one(cascade)
    if str(cascade.get('structure', '')).lower() == 'hcp' and 'row_assignment' not in cascade:
        cascade['row_assignment'] = dict(mode=row_assignment, status='not_run')

    _audit_population(info, cascade, anuvikar_cfg)

    if run_ml_enrichment_stage:
        ml_kwargs = dict(ml_enrichment_kwargs)
        if run_dislocation_stage:
            # Classification will be done in bhransha_vivechan, skip in ML stage
            ml_kwargs.setdefault('isAddClassification', False)
        else:
            ml_kwargs.setdefault('isAddClassification', True)
        add_classification = bool(ml_kwargs.pop('isAddClassification'))
        ml_kwargs.setdefault('classification_backend', classification_backend)
        cascade = run_ml_stage(
            cascade,
            strict=strict_ml,
            isInit=True,
            isAddClusterComparison=False,
            isAddClassification=add_classification,
            **ml_kwargs,
        )

    process_params = dict(
        method='fast2', isPlotData=True, alpha_value=LOOP_ALPHA,
        inflation_factor=LOOP_INFLATION, color_segments_by_character=True,
        classification_backend=classification_backend,
    )
    process_params.update(kwargs)
    process_params['resolve_hcp_displacement'] = bool(resolve_hcp_displacement)
    if run_dislocation_stage:
        # a loop split into partial loops: the parent loop in perfect mode, the partial loops in partial mode
        cascade['hcp_dissociated_as'] = 'partials' if detect_partials else 'parent'
        cascade['hcp_perfect_mode'] = hcp_perfect
        cascade = bhransha_vivechan(cascade, **process_params)
    cascade = label_cascade_coordinates(cascade)
    if fcc_vacancy_frank != 'off' and 'frank_jump' in cascade and run_dislocation_stage:
        from .fcc_vacancy_frank import attach_vacancy_frank
        attach_vacancy_frank(cascade, alpha_value=process_params.get('alpha_value'),
                             inflation_factor=process_params.get('inflation_factor', LOOP_INFLATION))

    if detect_partials and str(cascade.get('structure', '')).lower() == 'fcc':
        from .dissociation import annotate_cascade_dissociation
        r = annotate_cascade_dissociation(cascade)
        if 'fault_patches' in cascade and run_dislocation_stage:
            from .shockley_faults import attach_shockley_faults
            f = attach_shockley_faults(cascade, alpha_value=process_params.get('alpha_value'),
                                       inflation_factor=process_params.get('inflation_factor', LOOP_INFLATION),
                                       **({} if ribbon_touch_nn is None else dict(touch_nn=ribbon_touch_nn)))
            logger.info(f"  Shockley faults: {f['n_patches']} patches, {f['n_ribbons']} ribbons, "
                        f"{f['n_free']} free loops")
        if 'fault_jumps' in cascade and run_dislocation_stage:
            from .rim_fault import attach_rim_fault_content
            g = attach_rim_fault_content(cascade, **({} if ribbon_touch_nn is None else dict(touch_nn=ribbon_touch_nn)))
            logger.info(f"  loop sides: {g['ribbon']} ribbon, {g['spread']} spread, {g['compact']} compact; "
                        f"fault content {g['fault_content_total']:.1f} A^2; junctions {g.get('junctions') or {}}")
        logger.info(f"  partials: {r['n_dissociated']}/{r['n_total']} loops dissociated")
    elif sites:
        from .hcp_site_network import analyze
        analyze(cascade, native_field, detect_partials, native_lib)
        if site_archive is not None:
            from .hcp_site_archive import save_site_windows
            save_site_windows(site_archive, native_field)
    elif direct and str(cascade.get('structure', '')).lower() == 'hcp':
        from .hcp_direct_field import analyze
        analyze(cascade, native_field, detect_partials)
    elif detect_partials and str(cascade.get('structure', '')).lower() == 'hcp':
        from .hcp_partial_runtime import analyze_hcp_partials
        if native_lib and isinstance(native_field, dict) and native_field.get('status') == 'evaluated':
            from . import hcp_native_field
            from .hcp_native_partials import analyze_native_partials, link_parents
            lib = hcp_native_field.load(native_lib)
            try:
                analyze_native_partials(cascade, native_field, lib)
            finally:
                hcp_native_field.release(lib)
            link_parents(cascade)
        else:
            # No native field (multi-frame or non-LAMMPS input, older library):
            # pair-only record with the native status.
            analyze_hcp_partials(cascade)
            cascade['hcp_partial_analysis']['native_field'] = dict(
                status=native_field.get('status') if isinstance(native_field, dict) else 'not_available')

    if str(cascade.get('structure', '')).lower() == 'hcp':
        from .hcp_composite_field import finalize_hcp_field
        cascade['_hcp_axial_atom_path'] = str(xyz_path)
        try:
            finalize_hcp_field(cascade, native_field, detect_partials, hcp_full_basal_scan)
        finally:
            cascade.pop('_hcp_axial_atom_path', None)

    if include_aggregate_envelopes:
        from .aggregate_geometry import aggregate_envelopes
        cascade['aggregate_envelopes'] = aggregate_envelopes(cascade)

    if visualize:
        viz_path = output_dir / f"{xyz_path.stem}_vis.html"
        fig = plotCascadeMorphology(cascade, show_bulk=True)
        if fig:
            fig.write_html(str(viz_path))
            logger.info(f"  → {viz_path.name}")

    logger.info("Done.")
    return cascade


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _normalise_vis(visualize, total):
    """Turn the visualize arg into a parse_indices-compatible string."""
    if visualize is True:
        return 'count-5'
    if visualize is False or visualize is None:
        return 'none'
    if isinstance(visualize, int):
        return f'count-{visualize}'
    return str(visualize)


def _try_set_lib_path(cfg):
    """Best-effort search for the AnuVikar shared library."""
    import sys
    from pathlib import Path
    candidates = (('_build_mac', '.dylib'), ('_build', '.dylib')) if sys.platform == 'darwin' else (('_build', '.so'),)
    roots = [Path(__file__).resolve().parent.parent / "anuvikar", *map(Path, sys.path)]
    for pp in roots:
        for build, ext in candidates:
            lib = pp / build / f"libanuvikar_shared{ext}"
            if lib.exists():
                cfg['anuvikar_lib'] = str(lib)
                return


def _resolve_stage_flags(kwargs, dislocations_only=False):
    run_ml_enrichment_stage = bool(kwargs.pop('run_ml_enrichment', True))
    run_dislocation_stage = bool(kwargs.pop('run_dislocation_analysis', True))
    if dislocations_only:
        run_ml_enrichment_stage = False
        run_dislocation_stage = True
    return run_ml_enrichment_stage, run_dislocation_stage


def _audit_population(info, cascade, config):
    """Check periodic site conservation before accepting the loop geometry.

    Atoms read (AnuVikar's n_atoms_read, the one read of the frame) minus
    lattice sites (explicit cell counts) must equal I-V.
    Boundary-filtered, reference and multi-frame inputs are outside the contract.
    """
    structure = str(info.get('structure', '')).lower()
    if (config.get('ignore_boundary_defects', True)
            or structure not in ('bcc', 'fcc', 'hcp')
            or info.get('is_ref') or info.get('isRef') or config.get('all_frames')
            or str(info.get('xyz_file_type', '')).upper() != 'LAMMPS-XYZ'
            or info.get('xyz_column_start') != 2):
        return None
    import math
    cells = [info.get('n_cells_'+axis) for axis in 'xyz']
    if any(not isinstance(n, (int, float)) or n < 2 or int(n) != n for n in cells):
        return None
    atoms = cascade.get('n_atoms_read')
    box = cascade.get('box') or []
    if not isinstance(atoms, int) or atoms < 1 or len(box) != 3:
        return None
    ratio = math.sqrt(3) if structure == 'hcp' else 1.
    if not math.isclose(box[1]/cells[1], ratio*box[0]/cells[0], rel_tol=.005):
        return None
    sites = (2 if structure == 'bcc' else 4)*math.prod(int(n) for n in cells)
    if structure != 'hcp' and atoms <= .9*sites:
        return None                       # part of the box is empty: AnuVikar keeps the observed extent
    actual=int(cascade['n_sia'])-int(cascade['n_vac'])
    audit=dict(status='passed' if actual==atoms-sites else 'failed',atom_count=atoms,site_count=sites,
               expected_net_excess=atoms-sites,reported_net_excess=actual,
               method='periodic_atom_minus_site_count')
    cascade['population_audit']=audit
    if audit['status']=='failed':
        raise RuntimeError(f"{structure.upper()} population conservation failed: I-V={actual}, atoms-sites={atoms-sites}. "
                           "Check lattice/cell inputs and periodic site assignment; geometry is not certified.")
    return audit
