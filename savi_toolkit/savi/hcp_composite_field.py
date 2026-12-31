"""HCP composite reporting from the single-frame native field."""
import numpy as np

from .hcp_native_partials import _parent_winding


_CONTOUR_FAMILY = {'<0001>': 'c', '1/3<11-20>': 'a', '1/3<11-23>': 'c+a'}


def _offset(points, origin, box):
    d = np.asarray(points, float) - origin
    return d - box * np.rint(d / box)


def _four_patches(record, box, c):
    patches = record.get('patches', [])
    if len(patches) != 4 or record.get('components', len(patches)) != 4:
        return False
    for p in patches:
        s = p['sequence']
        if p['sites'] < 5 or abs(p['normal'][2]) <= np.cos(np.pi / 12):
            return False
        if '?' in s or 'HCCH' not in s or s.count('C') != 2:
            return False
    z = np.array([p['center_A'][2] for p in patches])
    # Cut the periodic height circle at its largest empty interval.
    z = np.sort(z % box[2])
    gaps = np.diff(np.r_[z, z[0] + box[2]])
    gaps = np.roll(gaps, -int(np.argmax(gaps)) - 1)
    return bool(gaps[:3].sum() < box[2]/2 and max(gaps[0], gaps[2]) <= c < gaps[1])


def _mixed_rim(rim):
    """Two locally persistent signed translations on distinct basal-rim sectors."""
    sectors = rim.get('sector_vectors_sixths', [])
    if len(sectors) != 8 or rim['interstitials'] <= rim['vacancies']:
        return False
    pure, mixed = set(), set()
    for i, sector in enumerate(sectors):
        for v in sector:
            if v is None or sector.count(v) < 2 or v[2] != 3:
                continue
            lateral = v[0]**2 + 3*v[1]**2
            if lateral == 0:
                pure.add(i)
            elif lateral == 12:
                mixed.add(i)
    outer = rim.get('outer_vector_sixths')
    return any(i != j for i in pure for j in mixed) and not (outer and abs(outer[2]) == 6)


def parent_evidence(cascade, field):
    """Save sufficient parent evidence for a perfect-only view of the same frame."""
    if not isinstance(field, dict):
        return dict(status='not_measured', objects=[])
    patch_field = field.get('composite_patches') or {}
    rim_field = field.get('basal_parent_winding') or {}
    patches_measured = patch_field.get('status') == 'evaluated'
    rim_measured = rim_field.get('status') == 'evaluated'
    if not (patches_measured or rim_measured):
        return dict(status=field.get('reason', 'not_measured'), objects=[])
    box = np.asarray(cascade['box'], float)
    c = float(cascade['lat_c'])
    unit = field.get('unit')
    if unit is None and cascade.get('lat_param') and cascade.get('lat_c'):
        a = float(cascade['lat_param'])
        unit = (a, 3 ** .5 * a, float(cascade['lat_c']))
    rims = _parent_winding(field, unit)['rims']
    objects = {}
    for r in rims:
        if _mixed_rim(r):
            objects[str(r['cluster_id'])] = dict(signature='mixed_rim_c_loop',
                                                center_A=r['center_A'], radius_A=r['radius_A'])
    for record in patch_field.get('clusters',[]):
        if _four_patches(record, box, c):
            cid = str(record['cluster_id'])
            if cid in objects:
                objects[cid] = dict(signature='ambiguous')
                continue
            objects[cid] = dict(signature='two_level_basal_fault',
                                patch_centers_A=[p['center_A'] for p in record['patches']],
                                patch_bounds_A=[p.get('offset_bounds_A') for p in record['patches']])
    # Two overlapping defect windows can sample the same physical sheet.
    # Keep overlapping four-patch assignments unassociated across clusters.
    candidates = [(cid,rec) for cid,rec in objects.items() if rec['signature']=='two_level_basal_fault']
    contested = set()
    for i,(cid,rec) in enumerate(candidates):
        for other,second in candidates[:i]:
            distances = np.linalg.norm(_offset(np.asarray(rec['patch_centers_A'])[:,None,:],
                                               np.asarray(second['patch_centers_A'])[None,:,:], box), axis=-1)
            if distances.min() <= 1.25*cascade['lat_param']:
                contested.update((cid,other))
    for cid in contested:
        objects[cid] = dict(signature='ambiguous')
    return dict(status='evaluated' if patches_measured and rim_measured else 'partially_measured',
                objects=[dict(cluster_id=k, **v) for k,v in objects.items()],
                full_enclosures=[{k:r.get(k, 'basal_disc') if k == 'geometry' else r[k]
                                  for k in ('cluster_id','family','vector_sixths','center_A','radius_A','geometry')}
                                 for r in rims if r['status']=='supported_enclosed_translation'])


def _owner(group, record, box, a):
    # A single compatible parent must enclose the local measurements. Never
    # choose between nearby competing envelopes simply by record order.
    points = record.get('patch_centers_A', [record.get('center_A')])
    if record['signature'] == 'ambiguous':
        return None
    ctr = np.asarray(points[0], float)
    q = _offset(points, ctr, box)
    eligible = []
    for j, loop in enumerate(group):
        if loop.get('loop_type') == 'vacancy' or loop.get('composite_child') or not len(loop.get('points', [])):
            continue
        outline = _offset(loop['points'], ctr, box)
        if np.all(q[:,:2] >= outline[:,:2].min(0)-a) and np.all(q[:,:2] <= outline[:,:2].max(0)+a):
            if outline[:,2].min()-2*a <= q[:,2].mean() <= outline[:,2].max()+2*a:
                eligible.append(j)
    return eligible[0] if len(eligible)==1 else None


def _patch_member(loop, record, box, a):
    if loop.get('loop_type') == 'vacancy':
        return False
    points = loop.get('points', [])
    if len(points) < 3:
        return False
    distances = []
    for center, bounds in zip(record['patch_centers_A'], record['patch_bounds_A']):
        if bounds is None:
            return False
        delta = _offset(points, center, box)
        outside = np.maximum(np.maximum(bounds[0] - delta, delta - bounds[1]), 0)
        distances.append(np.linalg.norm(outside, axis=1))
    # A member must follow the measured patch neighbourhood throughout. This
    # uses the same largest aperture plus smoothing width as the span links.
    return np.max(np.min(distances, axis=0)) <= (2.25 + .7) * a


def _locator(loop):
    points = np.asarray(loop['points'], float)
    return dict(count=len(points), first_A=points[0].tolist(), last_A=points[-1].tolist(),
                mean_A=points.mean(axis=0).tolist())


def _locate(group, ref, box):
    matches = []
    for i, loop in enumerate(group):
        if len(loop.get('points', [])) != ref['count']:
            continue
        loc = _locator(loop)
        if all(np.linalg.norm(_offset(loc[key], ref[key], box)) < 1.e-4
               for key in ('first_A', 'last_A', 'mean_A')):
            matches.append(i)
    return matches[0] if len(matches) == 1 else None


_PARTIAL_NAME = {'1/6<20-23>': 'c/2+p', 'c/2+p': 'c/2+p', 'c/2': 'c/2', '1/3<10-10>': 'p', '1/2<10-10>': 'p'}


def finalize_hcp_field(cascade, field, partials, full_basal_scan):
    """Attach field evidence and resolve its open spans against the finished loop geometry."""
    from .hcp_complexes import annotate_hcp_components
    from .hcp_native_partials import _basal_field_candidates

    annotate_hcp_components(cascade)
    if field is not None or 'hcp_parent_field' not in cascade:
        cascade['hcp_parent_field'] = parent_evidence(cascade, field)
    if full_basal_scan and not partials:
        if field and field.get('status') == 'evaluated' and 'basal' in field:
            cascade['hcp_basal_field'] = _basal_field_candidates(field)
        elif 'hcp_basal_field' not in cascade:
            status = (field or {}).get('status')
            cascade['hcp_basal_field'] = dict(status=status if status and status != 'evaluated' else 'not_measured',
                                              verified_candidates=[])
    report_composites(cascade, partials)


def report_composites(cascade, partials):
    from .hcp_collective import TWO_LAYER
    field = cascade.get('hcp_parent_field') or {}
    loops = {str(k):v for k,v in (cascade.get('loops') or {}).items()}
    box = np.asarray(cascade.get('box'), float)
    a = cascade.get('lat_param')
    analysis = cascade.get('hcp_partial_analysis') or {}
    for group in loops.values():
        for loop in group:
            loop.pop('hcp_composite_role', None)
            loop.pop('hcp_composite_id', None)
            loop.update(loop.pop('pre_composite_burgers_fields', {}))
            if 'pre_composite_burgers_type' in loop:
                loop['burgers_type'] = loop.pop('pre_composite_burgers_type')
            if not partials:
                for key in ('partial_spans','stacking_patches'):
                    loop.pop(key,None)
                for seg in (loop.get('composite') or {}).get('segments', []):
                    seg.pop('partial_spans',None)
    if partials and analysis and not cascade.get('hcp_direct') and box.shape==(3,) and a:
        from .hcp_patch_spans import corroborate
        corroborate(analysis, field, box, a, cascade.get("lat_c"))
    objects, neutral, unassociated = [], [], []
    if box.shape == (3,) and np.all(box>0) and a:
        for rec in field.get('objects', field.get('envelopes', [])):
            cid = str(rec['cluster_id'])
            group = loops.get(cid, [])
            cached = 'contours' in rec
            if cached:
                indices = [_locate(group, ref, box) for ref in rec['contours']]
                if not indices or None in indices:
                    unassociated.append(cid)
                    continue
                owner = indices[0]
            else:
                owner = _owner(group, rec, box, a)
                if owner is None:
                    unassociated.append(cid)
                    continue
                indices = [owner]
            parent = group[owner]
            kind = rec.get('signature')
            if parent.get('dissociated') or (parent.get('burgers_type') in TWO_LAYER
                                             and not (parent.get('composite') or {}).get('segments')):
                # The parent loop of a population read in pieces (interface._dissociated_parent), or one contour
                # read as a full c or c+a vector by the loop stage: its translation was read on the atoms. The field
                # object of the cluster (the pieces on their basal levels, or the basal faults on the terraces of a
                # stepped loop) is kept on it as evidence; it does not make the loop an envelope with no measured
                # rim (Zr 5 nm <c+a> loop at the two minima, from the atom file: the c+a loop of 170 A became
                # '||#' and counted nothing). The basal outlines stay loops; apply_basal_shear reads them.
                parent['field_object'] = dict(signature=kind, contours=len(indices))
                continue
            for i,loop in (enumerate(group) if not cached else []):
                if i == owner:
                    continue
                child=loop.get('composite_child') or {}
                parent_id=(parent.get('composite') or {}).get('id')
                linked=bool(parent_id is not None and child.get('parent_composite') == parent_id)
                if linked or (kind=='two_level_basal_fault' and not child and
                              _patch_member(loop,rec,box,a)):
                    indices.append(i)
            composite_id = f"{cid}:{parent.get('loop_index',owner)}"
            for i in indices[1:]:
                group[i]['hcp_composite_role'] = 'member'
                group[i]['hcp_composite_id'] = composite_id
            parent['hcp_composite_id'] = composite_id
            neutral.append(dict(cluster_id=cid, contours=[_locator(group[i]) for i in indices]))
            parent['hcp_composite_role'] = 'envelope'
            parent['pre_composite_burgers_type'] = parent.get('burgers_type')
            parent['pre_composite_burgers_fields'] = {
                k:parent.pop(k) for k in ('burgers_vector','burgers_magnitude','burgers_coeff',
                                         'burgers_confidence','burgers_method','burgers_candidates')
                if k in parent}
            parent['burgers_type'] = '||#'
            obj = dict(cluster_id=cid, parent_index=owner, contour_indices=indices,
                       kind='composite', closed_daughter_count=None)
            if partials and kind and (kind=='mixed_rim_c_loop' or analysis.get('composite_patches',{}).get('status')=='evaluated'):
                obj['signature'] = kind
                if kind=='two_level_basal_fault':
                    measured = next(r['patches'] for r in analysis['composite_patches']['clusters']
                                    if str(r['cluster_id'])==cid)
                    obj['patches'] = [{k:p[k] for k in ('sites','center_A','normal','sequence','edge_shear_sixths')
                                       if k in p} for p in measured]
                else:
                    obj['rim'] = next(r for r in analysis['basal_parent_winding']['rims']
                                      if str(r['cluster_id'])==cid)
                obj['field_verified_span_ids'] = [b['line_id'] for b in analysis.get('branches', [])
                    if b.get('corroboration',{}).get('status')=='supported'
                    and str(b.get('cluster_id'))==cid and (b.get('parent') or {}).get('index_in_cluster') in indices]
            objects.append(obj)
    # Existing displacement-footprint composites retain a single generic
    # envelope even when the new subtype measurement abstains.
    reported = {(obj['cluster_id'],obj['parent_index']) for obj in objects}
    for cid, group in loops.items():
        for j, parent in enumerate(group):
            composite = parent.get('composite') or {}
            if not composite.get('id') or (cid,j) in reported or parent.get('composite_child'):
                continue
            members = [j] + [k for k, child in enumerate(group)
                             if (child.get('composite_child') or {}).get('parent_composite') == composite['id']]
            obj = dict(cluster_id=cid, parent_index=j, contour_indices=members,
                       kind='composite', closed_daughter_count=None)
            if partials:
                obj['signature'] = None
                obj['field_verified_span_ids'] = [b['line_id'] for b in analysis.get('branches',[])
                    if b.get('corroboration',{}).get('status')=='supported' and str(b.get('cluster_id'))==cid
                    and (b.get('parent') or {}).get('index_in_cluster') in members]
            objects.append(obj)
    if not partials and 'objects' in field:
        cascade['hcp_parent_field'] = dict(status=field['status'], envelopes=neutral,
                                           full_enclosures=field.get('full_enclosures',[]),
                                           unassociated_clusters=unassociated)
    cascade['hcp_loop_analysis'] = dict(mode='partials' if partials else 'perfect_only',
                                        measurement_status=field.get('status','not_measured'), composites=objects,
                                        unassociated_clusters=sorted(set(unassociated + field.get('unassociated_clusters', []))),
                                        full_enclosures=field.get('full_enclosures',[]))
    if partials:
        result = cascade['hcp_loop_analysis']
        result['partial_measurement_status'] = analysis.get('composite_patches',{}).get('status','not_measured')
        # Spans live on their own layer. Each stretch has the endpoints for
        # which direct field verification actually exists.
        result['field_verified_partial_spans'] = [
            dict(line_id=b['line_id'], family=b['family'], burgers_vector=b['burgers_vector'],
                 field_evidence=b['corroboration']['method'], **stretch)
            for b in analysis.get('branches', [])
            for stretch in b.get('corroboration',{}).get('stretches', [])]
        result['direct_winding_span_ids'] = [b['line_id'] for b in analysis.get('branches', [])
                                             if b.get('field_verification', {}).get('status') == 'supported']
    # Existing contour geometry can include a fractional-family assignment.
    # A perfect-only view keeps that contour as unresolved geometry.
    full = {'<0001>', '1/3<11-20>', '1/3<11-23>'}
    enclosures = cascade['hcp_loop_analysis'].get('full_enclosures') or []
    rims_measured = ((cascade.get('hcp_partial_analysis') or {}).get('basal_parent_winding') or {}).get('rims') or []
    from .hcp_axial_rim import apply_axial_rims
    apply_axial_rims(cascade)
    perfect_contours = []
    for cid, group in loops.items():
        for j, loop in enumerate(group):
            family = loop.get('burgers_type')
            if loop.get('hcp_composite_role') or loop.get('composite_child') or loop.get('composite'):
                continue
            if family in full:
                rec = dict(cluster_id=cid, contour_index=j, family=family, evidence='contour_assignment')
                # The enclosure measured around the same population, where there is one: it
                # agrees, differs (a relaxed object can carry another translation than its
                # contour family) or is silent (no supported enclosure for this cluster).
                found = [e for e in enclosures if str(e['cluster_id']) == str(cid)]
                if found:
                    same = [e for e in found if _CONTOUR_FAMILY.get(family) == e['family']]
                    e = (same or found)[0]
                    rec['enclosure'] = dict(status='agrees' if same else 'differs', family=e['family'],
                                            vector_sixths=e['vector_sixths'], geometry=e.get('geometry', 'basal_disc'))
                else:
                    # why it is silent: the measurement's own reason for this cluster, or no measurement
                    rim = next((r for r in rims_measured if str(r.get('cluster_id')) == str(cid)), None)
                    h = (rim or {}).get('habit') or {}
                    why = (h.get('reason') or rim.get('habit_ineligible') or rim.get('reason')) if rim else 'no_enclosure_measurement'
                    rec['enclosure'] = dict(status='silent', reason=why)
                perfect_contours.append(rec)
            elif loop.get('layer_patch') and family == '1/6<20-23>':
                # a one-layer c/2+p loop of the layer-patch pass: its half-step is measured from the field
                # (one extra basal layer), in either mode, so a perfect-only view keeps it
                continue
            elif loop.get('basal_shear'):
                # a basal shear outline (hcp_collective.apply_basal_shear) is p in either mode
                continue
            elif not partials and family in ('1/6<20-23>', 'c/2', 'c/2+p', '1/3<10-10>', '1/2<10-10>'):
                loop['burgers_type'] = 'undetermined'
                for key in ('burgers_vector','burgers_coeff','burgers_magnitude','burgers_confidence','burgers_candidates'):
                    loop.pop(key,None)
                loop['burgers_method'] = 'fractional_content_outside_mode'
                # Preserve the member family and its scope when a signed partial is outside the mode.
                name = _PARTIAL_NAME.get(family, family)
                loop['burgers_annotation'] = dict(
                    status='partial_outside_mode', family=name, read_as=family,
                    members=int(loop.get('component_size') or 0),
                    reason=f"The members read {name}{'' if name == family else ' (' + family + ')'}, a partial vector. "
                           'Perfect mode reports the family supported by these members. The signed partial '
                           'assignment requires partial mode.')
    if 'hcp_basal_field' in cascade:
        from .hcp_native_partials import uncovered_basal_spans
        cascade['hcp_loop_analysis']['full_basal_spans'] = uncovered_basal_spans(
            cascade, cascade['hcp_basal_field']['verified_candidates'])
    cascade['hcp_loop_analysis']['perfect_family_contours'] = perfect_contours
    from .composite_caps import annotate_readings
    annotate_readings(cascade)
    from .hcp_collective import apply_basal_shear, apply_small_unread
    apply_small_unread(cascade)          # again, now that the contours without a vector carry their reading
    apply_basal_shear(cascade, partials)
    # The support layer (hcp_complexes, the viewer's "context-significant contours" and the opt-in context view
    # of significance) was made before the rules above; made again on the loops as they now are, it no longer
    # counts a basal outline shown with its parent or an outline with too few atoms (section H.7).
    from .hcp_complexes import annotate_hcp_components
    annotate_hcp_components(cascade)
    from .hcp_family_evidence import annotate_likely, classify_loop, report_sizes
    for group in loops.values():
        for loop in group:
            classify_loop(loop)
    annotate_likely(cascade)
    report_sizes(cascade)
    if 'loop_stats' in cascade:
        from .interface import analyze_loop_lengths
        cascade['loop_stats'] = analyze_loop_lengths(cascade)
