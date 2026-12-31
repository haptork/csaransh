"""Population accounting and local geometry of full-vector HCP interstitial rims."""
from collections import Counter

import numpy as np

from .hcp_collective import collective_displacement
from .parent_directions import PURE_SHARE


def _counted(cascade, cid, lines_data, loops):
    # The frame-level pass later stores this same verdict. At this point the
    # new line inventory still lives in the cluster-local reconstruction.
    field = dict(cascade, lines={cid: lines_data})
    return [lp for lp in loops if not lp.get('composite_child')
            and lp.get('hcp_composite_role') != 'member'
            and (collective_displacement(field, cid, lp) or {}).get('verdict') != 'not collective']


def _cut_volume(loops, vector, a, c, box):
    count = length = 0.0
    omega = np.sqrt(3) * a*a*c / 4
    for lp in loops:
        points = np.asarray(lp['points'], float)
        if len(points) < 4 or not np.isfinite(points).all():
            return None
        steps = np.diff(points, axis=0)
        periodic = box > 0
        steps[:, periodic] -= box[periodic] * np.rint(steps[:, periodic] / box[periodic])
        q = np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])
        # A line that winds through the periodic cell has no bounded cut volume.
        if np.linalg.norm(q[-1]) > 1.e-4*a:
            return None
        area = .5 * np.cross(q[:-1], q[1:]).sum(axis=0)
        count += abs(float(area @ vector)) / omega
        length += float(np.linalg.norm(steps, axis=1).sum())
    width = .5*a
    allowance = (width*length + len(loops)*np.pi*width**2)*np.linalg.norm(vector)/omega
    return dict(implied_atoms=float(count), allowance_atoms=float(allowance),
                length_A=length, contours=len(loops))


def _adopted_atoms(loops):
    return len({row for loop in loops for row in (loop.get('adopted_sia') or {}).get('coord_indices', ())})


def _full_translations(table):
    """Full lattice translations a population can carry: the c and c+a parents of the table, and the three
    basal <a> translations (each c+a parent less c). Returns vectors (A), four-index directions and Burgers
    types by name. A sheet of <a> rows is thick along its rows at temperature, because which atom of a
    crowded row counts as the interstitial moves along the row; without the <a> entries such a loop was never
    tested as one continuous cut."""
    parents = {name: np.asarray(v, float) for name, v in table.parents.items()}
    indices = {name: tuple(int(i) for i in table.indices[name]) for name in table.parents}
    types = {name: table.burgers_type[name] for name in table.parents}
    c = parents.get('<c>')
    if c is not None:
        for name in list(parents):
            ind = indices[name]
            if name == '<c>' or ind[3] == 0:
                continue
            basal = ind[:3] + (0,)
            if basal in indices.values() or tuple(-i for i in basal) in indices.values():
                continue
            key = '<a>' + name[name.rfind('_'):] if '_' in name else '<a>'
            parents[key], indices[key], types[key] = parents[name] - c, basal, '1/3<11-20>'
    return parents, indices, types


def competing_sheets(cascade, cid, lines_data, loops, table):
    """Budget a coherent, single-variant population only when several sheets report full rims."""
    if len(loops) < 2 or any(lp.get('composite') or lp.get('composite_child') for lp in loops):
        return None
    members = [l for l in lines_data['lines'] if 'del' not in l and 'parent' not in l]
    parents, parent_indices, parent_type = _full_translations(table)
    translations = {}
    for name in parents:
        indices = parent_indices[name]
        translations[indices] = translations[tuple(-i for i in indices)] = name
    votes = Counter(translations.get(tuple(int(i) for i in (l.get('forceAlign') or {}).get('type4_canonical', ())))
                    for l in members)
    if not votes:
        return None
    label, n = votes.most_common(1)[0]
    if label not in parents or n < PURE_SHARE * len(members):
        return None
    counted = _counted(cascade, cid, lines_data, loops)
    sheets = {(lp.get('sheet') or {}).get('index', -1) for lp in counted}
    if len(sheets - {-1}) < 2 or any(lp['burgers_type'] != parent_type[label] for lp in counted):
        return None
    # A shared family label can hide different c+a variants. Count a full cut
    # only when each competing trace carries this particular translation.
    indices = parent_indices[label]
    if any(tuple(int(i) for i in lp['orient_full']) not in (indices, tuple(-i for i in indices)) for lp in counted):
        return None
    v = np.asarray(parents[label])
    a, c = cascade['lat_param'], cascade['lat_c']
    result = _cut_volume(counted, v, a, c, np.asarray(cascade['box'][:3]))
    if result is None:
        return None
    result['adopted_atoms'] = _adopted_atoms(counted)
    return dict(population=int(cascade['cluster_sizes'][cid]), variant=label, vector_A=v.tolist(),
                family=parent_type[label], indices=indices, member_votes=n, members=len(members),
                boundary_width_A=.5*a, sheets=result)


def _interstitials(loops):
    return sum(int(lp.get('n_sia') or 0) for lp in loops)


# HD-003 (3 nm c+a at the minima: two one-layer sheets whose net content is about c) and HD-005 (the owner, 11
# December: perfect mode has two sub-modes).
FIELD_MAJORITY = 2.0 / 3.0          # as composite_caps.MEMBER_MAJORITY
PERFECT_MODES = ('strict', 'dissociated')
_RULES = PERFECT_MODES + ('v25', 'partials')


def parent_rule(cascade=None):
    """How a loop that is read in one-layer pieces is reported (HD-003, HD-005).

    'strict'       perfect mode, strict sub-mode (the default of perfect mode): the parent loop. Its parent is the
                   one the pair fields and the bond classes of the pieces agree on (field_parent, option A of
                   HD-003); where they do not agree the rule before HD-003 decides (every decisive piece names one
                   parent, then E61).
    'dissociated'  perfect mode, dissociated sub-mode: the same parent is found, and the partial loops it has split
                   into are the result, one per sheet with the half-step most of its readings name, the wall
                   pieces of the fault tube attached to them; each carries the parent they add up to
                   (``partial_of``). Where no parent is named, the measured partial loops.
    'v25'          the rule before HD-003. Partial mode keeps it until the owner decides that mode.
    'partials'     option B of HD-003 as built on 11 December (no parent from the pieces; evidence only).

    The sub-mode is cascade['hcp_perfect_mode'], set by savi.easy from the keyword hcp_perfect. The environment
    variable SAVI_HCP_PARENT overrides it for every record of the process (evidence replays; 'field' is the earlier
    name of 'strict')."""
    import os
    rule = os.environ.get('SAVI_HCP_PARENT')
    if rule:
        rule = 'strict' if rule == 'field' else rule
        if rule not in _RULES:
            raise ValueError(f'SAVI_HCP_PARENT={rule!r}: expected one of {", ".join(_RULES)} (or field)')
        return rule
    if cascade is not None:
        rule = cascade.get('hcp_perfect_mode')
        if rule:
            if rule not in _RULES:
                raise ValueError(f'hcp_perfect_mode={rule!r}: expected one of {", ".join(_RULES)}')
            return rule
        if cascade.get('hcp_dissociated_as') == 'partials':
            return 'v25'
    return 'strict'


def names_field_parent(cascade=None):
    """True in the two sub-modes of perfect mode: the parent of the pieces is asked of their pair fields and bond
    classes (field_parent) before the rule of v25."""
    return parent_rule(cascade) in PERFECT_MODES


def pieces_net(cascade, cid, lines_data, loops):
    """What the pieces of one population read together (HD-003, both options): option A's parent (field_parent)
    or the reason there is none, with the pair-field and bond-class shares. An annotation; it decides nothing."""
    counted = _counted(cascade, cid, lines_data, loops)
    named = [(lp, (lp.get('burgers_reading') or {}).get('e1_parent')) for lp in counted
             if (lp.get('burgers_reading') or {}).get('e1_decisive')]
    if not named:
        return None
    weight = Counter()
    for lp, label in named:
        weight[label] += _interstitials([lp])
    total = sum(weight.values())
    ranked = weight.most_common()
    fp = field_parent(counted, named)
    return dict(parent=fp['parent'], why=fp['why'], majority=fp['majority'],
                bond_classes={k: int(v) for k, v in fp['bond_classes'].items()},
                bond_class_share=fp['bond_class_share'], sheets=fp['sheets'], share=fp['share'],
                readings={k: int(v) for k, v in weight.items()},
                decisive_interstitials=int(total), counted_interstitials=int(_interstitials(counted)),
                pieces=len(named), counted_pieces=len(counted),
                runner_up=ranked[1][0] if len(ranked) > 1 else None,
                margin=float((ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0)) / max(1, total)),
                rule='HD-003 pair-field majority, bond classes agree')


def _field_majority(named):
    """The parent named by FIELD_MAJORITY of the interstitials of the decisive pieces, or None."""
    weight = Counter()
    for lp, label in named:
        weight[label] += _interstitials([lp])
    total = sum(weight.values())
    if not total:
        return None
    label, w = weight.most_common(1)[0]
    return label if w >= FIELD_MAJORITY * total else None


def _bond_classes(pieces):
    """Interstitials of the pieces by the parent their bond classes name (E3, composite_caps.bond_class_estimate)."""
    weight = Counter()
    for lp in pieces:
        p3 = ((lp.get('burgers_reading') or {}).get('e3') or {}).get('nearest_parent')
        if p3:
            weight[p3] += _interstitials([lp])
    return weight


def _asked(counted):
    # Interstitials on basal <a> rows are not part of a c or c+a cut (choose_rim leaves their contours beside
    # it), so they are not asked of the pieces either.
    return [lp for lp in counted if lp.get('composite') or lp.get('burgers_type') != '1/3<11-20>']


def field_parent(counted, named):
    """Option A's parent of one population (HD-003), or None with the reason.

    The parent is the one the pair fields of FIELD_MAJORITY of the decisive interstitials name (_field_majority),
    when the bond classes of those pieces name it too (FIELD_MAJORITY of the interstitials of the pieces that have a
    bond-class estimate): E1 and E3 of composite_caps.burgers_reading must agree on the parent of the pieces, as
    they must for one object to read standard. The pieces whose pair field names it, decisive or not, must lie on
    two sheets or more and hold PURE_SHARE of the interstitials asked of a cut.
    2 nm c+a ellipse at NVT 10000: the pair fields of pieces of 67 and 12 interstitials name c+a_0, the bond classes
    of the 67 name c, and the whole-layer displacement step of the atoms reads c: no parent. 3 nm c+a at the
    minima: pair fields c (86 and 8 of 103), bond classes c (86 of 94): parent c, as the step reads.
    Where there is none, pair_field_population keeps the v25 rule (all decisive pieces name one parent, E61 after).
    Returns dict(parent, why, majority, bond_classes, bond_class_share, sheets, share)."""
    out = dict(parent=None, majority=None, bond_classes={}, bond_class_share=0.0, sheets=0, share=0.0)
    if not named:
        return dict(out, why='no_decisive_piece')
    label = _field_majority(named)
    if label is None:
        return dict(out, why='no_majority')
    out['majority'] = label
    bc = _bond_classes([lp for lp, l in named if l == label])
    out['bond_classes'] = dict(bc)
    out['bond_class_share'] = round(bc[label] / sum(bc.values()), 3) if bc else 0.0
    pieces = [lp for lp in counted if (lp.get('burgers_reading') or {}).get('e1_parent') == label]
    out['sheets'] = len({(lp.get('sheet') or {}).get('index', -1) for lp in pieces} - {-1})
    out['share'] = round(_interstitials(pieces) / max(1, _interstitials(_asked(counted))), 3)
    if not bc:
        return dict(out, why='no_bond_classes')
    if out['bond_class_share'] < FIELD_MAJORITY - 1e-9:
        return dict(out, why='bond_classes_disagree')
    if not str(label).startswith('<c'):
        return dict(out, why='not_a_c_parent')
    if out['sheets'] < 2:
        return dict(out, why='one_sheet')
    if out['share'] < PURE_SHARE:
        return dict(out, why='coverage')
    return dict(out, parent=label, why='parent')


def pair_field_population(cascade, cid, lines_data, loops, table):
    """Budget one population by its pair field when its sheets do not all report the same full rim.

    A loop that has turned on its glide cylinder can be stepped: pieces on different planes. Where a piece
    lies on the basal plane its dumbbells read half-steps, so that piece is read as a composite, and the line
    directions of the cluster no longer vote for one translation (Zr 5 nm <c+a> interstitial loop at the
    energy minimum: 11 contours, 774 A, 209 of 400 lines along the translation; on the atoms 400 rows along
    one <11-23>, one extra atom each, on two basal terraces and a steep riser). The displaced atom-site
    pairs still give the translation of every piece (composite_caps.pair_resultant). When every counted piece
    with a decisive pair field names the same c or c+a parent, and the pieces whose field names it, decisive or
    not, lie on two sheets or more and hold PURE_SHARE of the counted interstitials, the population is budgeted
    as one cut of that parent, as competing_sheets does for sheets that all report the full rim. The decision
    stays with choose_rim.
    """
    counted = _counted(cascade, cid, lines_data, loops)
    named = [(lp, (lp.get('burgers_reading') or {}).get('e1_parent')) for lp in counted
             if (lp.get('burgers_reading') or {}).get('e1_decisive')]
    basis = 'pair_field'
    if names_field_parent(cascade):
        # Option A of HD-003 (both sub-modes of perfect mode, HD-005): the parent the measured field gives. A piece of a few
        # atoms on a step can read a neighbouring parent (3 nm c+a at the relaxed minimum: pieces of 86 and 8
        # atoms read c, one of 9 reads c+a_5); the parent is the one that holds FIELD_MAJORITY of the decisive
        # interstitials, and pieces whose pair field names it without being decisive count for the sheets. The
        # bond classes of those pieces must name it too (field_parent): that agreement is what licenses the
        # majority and leaving E61 out (interface._dissociated_parent). Without it the v25 rule below decides, as
        # in the default (5 nm c+a at 100 to 300 K: unanimous c+a, bond classes not agreeing, v25 keeps c+a).
        label = field_parent(counted, named)['parent']
        if label is not None and label in table.parents:
            basis = 'pair_field_majority'
    if basis == 'pair_field':
        labels = {label for _, label in named}
        if len(labels) != 1:
            return None
        label, = labels
        if label not in table.parents:
            return None
    # The pieces of the cut: every piece whose pair field names the parent, decisive or not.
    pieces = [lp for lp in counted if (lp.get('burgers_reading') or {}).get('e1_parent') == label]
    if len({(lp.get('sheet') or {}).get('index', -1) for lp in pieces} - {-1}) < 2:
        return None
    if _interstitials(pieces) < PURE_SHARE * _interstitials(_asked(counted)):
        return None
    indices = tuple(int(i) for i in table.indices[label])
    v = np.asarray(table.parents[label], float)
    result = _cut_volume(pieces, v, cascade['lat_param'], cascade['lat_c'], np.asarray(cascade['box'][:3]))
    if result is None:
        return None
    result['adopted_atoms'] = _adopted_atoms(pieces)
    members = [l for l in lines_data['lines'] if 'del' not in l and 'parent' not in l]
    votes = sum(tuple(int(i) for i in (l.get('forceAlign') or {}).get('type4_canonical', ()))
                in (indices, tuple(-i for i in indices)) for l in members)
    return dict(population=int(cascade['cluster_sizes'][cid]), variant=label, vector_A=v.tolist(),
                family=table.burgers_type[label], indices=indices, member_votes=int(votes), members=len(members),
                boundary_width_A=.5*cascade['lat_param'], sheets=result, basis=basis,
                pair_share=_interstitials(pieces) / max(1, _interstitials(_asked(counted))), pieces=len(pieces))


def choose_rim(cascade, cid, lines_data, loops, budget, sheet_loops=()):
    """Compare the two cut volumes and, for a bent single cut, test its row coverage."""
    result = dict(budget, sheets=dict(budget['sheets']), decision='unresolved', parent=None)
    counted = _counted(cascade, cid, lines_data, loops)
    beside = 0
    if budget.get('basis') in ('pair_field', 'pair_field_majority'):
        # Interstitials on basal <a> rows are not part of a c or c+a cut: their contours stay beside it and
        # their interstitials are not asked of it.
        others = [lp for lp in counted if lp['burgers_type'] != budget['family']]
        if all(lp['burgers_type'] == '1/3<11-20>' and not lp.get('composite') for lp in others):
            counted = [lp for lp in counted if lp['burgers_type'] == budget['family']]
            beside = _interstitials(others)
            result['beside'] = dict(contours=len(others), interstitials=beside)
    if len(counted) != 1 or counted[0]['burgers_type'] != budget['family'] or counted[0].get('composite'):
        result['reason'] = 'no_single_full_parent'
        return result
    indices = budget.get('indices')
    if indices is not None and tuple(counted[0]['orient_full']) not in (indices, tuple(-i for i in indices)):
        result['reason'] = 'different_parent_translation'
        return result
    parent = _cut_volume(counted, np.asarray(budget['vector_A']), cascade['lat_param'],
                         cascade['lat_c'], np.asarray(cascade['box'][:3]))
    if parent is None:
        result['reason'] = 'open_or_winding_parent'
        return result
    parent['adopted_atoms'] = _adopted_atoms(counted)
    result['parent'] = parent
    for model in (result['sheets'], parent):
        low = budget['population'] - beside
        high = low + model.get('adopted_atoms', 0)
        estimate, tolerance = model['implied_atoms'], model['allowance_atoms']
        model['consistent'] = max(abs(low-estimate), abs(high-estimate)) <= tolerance
        # An outside survivor may extend the measured rim. If assigning its
        # population could change the verdict, conservation cannot decide it.
        model['population_sensitive'] = not model['consistent'] and low-tolerance <= estimate <= high+tolerance
    if any(model['population_sensitive'] for model in (result['sheets'], parent)):
        result['reason'] = 'depends_on_adopted_population'
        return result
    if result['sheets']['consistent'] != parent['consistent']:
        result['decision'] = 'parent' if parent['consistent'] else 'sheets'
    result['reason'] = ('one_population_fits' if result['decision'] != 'unresolved'
                        else 'both_fit' if parent['consistent'] else 'neither_fits')
    # A genuine bent cut can partition into planar patches whose individual
    # volumes add to the same excess. The continuous surface must also account
    # for the occupied rows throughout the footprint.
    # A basal <a> translation needs no fitted surface for this test. The extra atom of a crowded <11-20> row is
    # not held at one place along the row, so where the survivors stand along their rows says nothing about
    # the cut: sheets of survivors are not separate cuts. When every row through the footprint is displaced
    # once, with no row twice and no hole, and the one cut holds the population, the borders between the
    # sheets carry no Burgers vector and the cluster is one loop (Zr 3 nm <a> loop at 300 K: sheets of 68 and
    # 24 survivors 33 deg apart, three contours of 74, 67 and 55 A; one cut of 96 A, 96 rows, largest gap 2.1 A).
    # A c+a translation is tested the same way, with one more condition. Its rows hold the extra atom at a
    # place, so two cuts of one translation side by side at different heights are possible; the places of
    # neighbouring rows must then follow each other along the translation, with no tear (single_cut_coverage).
    # A loop turning on its glide cylinder passes through such states (Zr 3 nm <c+a> loop at step 50 of the
    # minimisation: sheets of 124 and 27 survivors, contours of 93 and 72 A; on the atoms one surface of 150
    # rows, 23 deg from the basal plane). The pure c translation keeps its own test (_axial_columns).
    surface = counted[0].get('rim_surface')
    vector = np.asarray(budget['vector_A'], float)
    basal_rows = not surface and abs(vector[2]) <= 1.e-6*np.linalg.norm(vector)
    inclined_rows = not surface and not basal_rows and np.linalg.norm(vector[:2]) > 1.e-6*np.linalg.norm(vector)
    if parent['consistent'] and result['sheets']['consistent'] and (surface or basal_rows or inclined_rows):
        evidence = single_cut_coverage(cascade, lines_data, counted[0], budget, cid=cid if inclined_rows else None)
        result['single_cut'] = evidence
        if evidence['supported']:
            result.update(decision='parent',
                          reason='continuous_bent_row_surface' if surface else 'one_displaced_row_per_lattice_row')
    if result['reason'] == 'both_fit' and sheet_loops and not (
            parent['adopted_atoms'] or result['sheets'].get('adopted_atoms')):
        sheets = _counted(cascade, cid, lines_data, sheet_loops)
        columns = _axial_columns(cascade, cid, lines_data, counted[0], sheets, budget)
        if columns is not None:
            result['axial_columns'] = columns
            if columns['supported']:
                result.update(decision='parent', reason=columns.get('reason', 'single_axial_column_occupancy'))
    return result


def _axial_columns(frame, cid, data, parent, sheets, budget):
    """Test integer occupancy in the interior overlap of two claimed full axial cuts.

    The four basal-column positions are the orthorhombic HCP basis used by
    AnuVikar's NextExpected. Sum actual atoms (+1) and reference sites (-1),
    including neutral pairs, on the nearest registered column.
    """
    from scipy.spatial import cKDTree
    from shapely import contains_xy
    from shapely.geometry import Polygon
    from .hcp_sheets import HCP_SHEET_MIN_ATOMS

    vector = np.asarray(budget['vector_A'])
    if (np.linalg.norm(vector[:2]) > 1.e-6*np.linalg.norm(vector)
            or budget['member_votes'] < .9*budget['members'] or budget['members'] < 24):
        return None
    rows = frame['coords']
    if not len(frame.get('co_defects', [])) or frame.get('origin') is None:
        return None
    if any(r[5] and (str(r[4]) != str(cid) or r[3] != 1) for r in rows):
        return None
    a = float(frame['lat_param'])
    box = np.asarray(frame['box'][:3], float)
    if np.any(box <= 0):
        return None
    centre = np.mean(np.asarray(parent['points'])[:-1], axis=0)
    members = [l for l in data['lines'] if 'del' not in l and 'parent' not in l]
    starts = np.array([l['eq'].r for l in members], float)
    steps = np.array([l['eq'].r2 for l in members], float)-starts
    steps -= box*np.rint(steps/box)
    mid = starts+.5*steps-centre
    mid -= box*np.rint(mid/box)
    xy = mid[:, :2]/a
    sectors = _sectors(xy)
    if min(np.bincount(sectors, minlength=4)) < 3:
        return None
    rms = _heldout(xy, mid[:, 2]/a, sectors, 1)
    whole_parent_planar = (budget['member_votes'] == budget['members'] and rms is not None and rms <= .5)
    polygons = []
    for loop in [parent, *sheets]:
        q = np.asarray(loop['points'], float)[:, :2].copy()
        q -= box[:2]*np.rint((q-centre[:2])/box[:2])
        polygon = Polygon(q)
        if not polygon.is_valid or polygon.area <= 0 or np.any(np.abs(np.diff(q, axis=0)) >= box[:2]/2):
            return None
        polygons.append(polygon)
    bounds = np.array([p.bounds for p in polygons])
    low, high = bounds[:, :2].min(0)-2*a, bounds[:, 2:].max(0)+2*a
    if np.any(high-low >= box[:2]):
        return None
    period = a*np.array([1., np.sqrt(3)])
    origin = np.asarray(frame['origin'][:2])*period
    first = np.floor((low-origin)/period).astype(int)-1
    last = np.ceil((high-origin)/period).astype(int)+1
    if np.prod(last-first+1) > 250_000:
        return None
    cells = np.mgrid[first[0]:last[0]+1, first[1]:last[1]+1].reshape(2,-1).T
    offsets = np.array([[0.,0.], [.5,1/6], [.5,.5], [0.,2/3]])
    columns = origin + ((cells[:,None,:]+offsets)*period).reshape(-1,2)
    interior = contains_xy(polygons[0].buffer(-.5*a), columns)
    boundary_and_interior = contains_xy(polygons[0].buffer(.5*a), columns)
    multiplicity = np.sum([contains_xy(p.buffer(-.5*a), columns) for p in polygons[1:]], axis=0)
    overlap = interior & (multiplicity >= 2)
    # An isolated axial sheet may acquire a nested outline when its displaced rows
    # spread in height. Two same-sign full cuts require TWO excess atoms on their
    # common columns, irrespective of the heights or slopes of the cuts.
    nested = None
    if len(sheets) == 2:
        major, minor = sorted(polygons[1:], key=lambda p: p.area, reverse=True)
        width = .5*a
        if polygons[0].buffer(width).covers(minor) and minor.difference(major).buffer(-width).is_empty:
            vicinity = contains_xy(minor.buffer(width), columns)
            common = contains_xy(minor.intersection(major).intersection(polygons[0]), columns)
            # A sub-resolution sliver can pass between columns. Its entire
            # uncertainty band must then be inside both proposed outer rims.
            if not common.any() and minor.buffer(-width).is_empty:
                if major.covers(minor.buffer(width)) and polygons[0].covers(minor.buffer(width)):
                    common = vicinity
            if common.sum() >= HCP_SHEET_MIN_ATOMS:
                nested = (common, vicinity)
    full_test = whole_parent_planar and overlap.sum() >= HCP_SHEET_MIN_ATOMS
    if not full_test and nested is None:
        return None
    points = np.asarray([r[:2] for r in rows], float)
    points -= box[:2]*np.rint((points-centre[:2])/box[:2])
    local = ((points >= low) & (points <= high)).all(1)
    charges = np.array([1 if r[3] == 1 else -1 for r in rows])
    # This is a complete, isolated signed column population. Incomplete
    # records, adopted atoms or an unmatched exterior remain unresolved.
    if charges.sum() != budget['population'] or charges[local].sum() != budget['population']:
        return None
    tree = cKDTree(columns)
    distance, index = tree.query(points[local])
    occupancy = np.bincount(index, weights=charges[local], minlength=len(columns))
    # Nearest possible projected HCP columns are a/sqrt(3) apart. Within a/4
    # their individual assignments are unique even near a fault.
    ambiguous = np.bincount(index, weights=distance>.25*a, minlength=len(columns)) > 0
    bad_inner = int(np.count_nonzero(occupancy[interior] != 1))
    bad_outer = int(np.count_nonzero(occupancy[~boundary_and_interior] != 0))
    uncertain = int(np.count_nonzero(ambiguous))
    result = dict(supported=bool(full_test and not (bad_inner or bad_outer or uncertain)),
                planar_heldout_rms_A=None if rms is None else rms*a,
                interior_columns=int(interior.sum()), inconsistent_interior=bad_inner,
                inconsistent_exterior=bad_outer, uncertain_columns=uncertain,
                overlapping_interior_columns=int(overlap.sum()),
                overlap_with_one_extra=int(np.count_nonzero(occupancy[overlap] == 1)),
                overlap_with_multiple_extras=int(np.count_nonzero(occupancy[overlap] >= 2)))
    if nested is not None and not result['supported']:
        common, vicinity = nested
        # An off-column atom can change the count on a neighbouring column as well
        # as on its nearest one. Exclude such evidence throughout the common area.
        uncertain_near = ambiguous.copy()
        for neighbours in tree.query_ball_point(points[local][distance > .25*a], a/np.sqrt(3)):
            uncertain_near[neighbours] = True
        result.update(nested_test_columns=int(common.sum()),
                      nested_single_columns=int(np.count_nonzero(occupancy[common] == 1)),
                      nested_uncertain_columns=int(np.count_nonzero(uncertain_near & common)),
                      nested_multiple_in_band=int(np.count_nonzero(occupancy[vicinity] >= 2)))
        if (not bad_outer and not np.any(uncertain_near[common]) and np.all(occupancy[common] == 1)
                and not np.any(occupancy[vicinity] >= 2)):
            result.update(supported=True, reason='nested_axial_single_occupancy')
    return result


ROW_TEAR_B = 1.5      # neighbouring rows of one cut hold their places within this many |b| along the translation
ROW_NEIGHBOUR_A = 1.0 # rows this close across the translation are neighbours, in units of a
ROW_ONE_SURFACE = 0.9 # share of the rows that are displaced once and lie on one continuous surface
ROW_SAME_A = 0.1      # lattice sites this close across the translation are on one row, in units of a


# Calibrated on the relaxed Zr controls by row_extra_atoms.py (handover H.5/H.7).
# Use only as corroboration of repeated rows when a parent is inferred from a pair field.
PARENT_AXIS_SHARE = 0.65


def parent_axis_share(cascade, cid, unit):
    """Fraction of the cluster's displaced-atom amplitudes along a proposed parent axis.

    Read every occupied site group, including the surviving interstitials. Opposite
    shears can give an axial mean even when individual atoms move across that axis.
    """
    coords = cascade.get('coords', [])
    offsets = []
    first = 0
    for end in cascade.get('co_defects', []):
        group = coords[first:end]
        first = end
        if len(group) < 2 or str(group[0][4]) != str(cid) or group[0][3] != 0:
            continue
        site = np.asarray(group[0][:3], float)
        offsets.extend(np.asarray(atom[:3], float) - site for atom in group[1:] if atom[3] == 1)
    if not offsets:
        return None
    shifts = np.asarray(offsets)
    box = np.asarray(cascade['box'][:3], float)
    periodic = box > 0
    shifts[:, periodic] -= box[periodic] * np.rint(shifts[:, periodic] / box[periodic])
    lengths = np.linalg.norm(shifts, axis=1)
    use = lengths > 0.5  # angstroms, as for the independent row measure
    if use.sum() < 8:
        return None
    return float(np.abs(shifts[use] @ unit).sum() / lengths[use].sum())


def _site_rows(cascade, cid, members, origin, fallback):
    """Lattice site and surviving interstitial of every member line (midpoint where a line has none).

    Rows along <11-23> of the two HCP sublattices are a/(2 sqrt 3) = 0.29 a apart across the translation, closer
    than a line midpoint is known. The lattice site of the line is exact, so it names the row."""
    box = np.asarray(cascade['box'][:3], float)
    periodic = box > 0
    rows = cascade['clusters'][cid]
    coords = cascade['coords']
    sites, places = fallback.copy(), fallback.copy()
    for k, line in enumerate(members):
        points = [coords[rows[i]] for i in (q[1] if isinstance(q, (list, tuple)) else q for q in line.get('points', ()))
                  if isinstance(i, (int, np.integer)) and i < len(rows)]
        for target, wanted in ((sites, lambda p: p[3] == 0), (places, lambda p: p[3] == 1 and len(p) > 5 and p[5] == 1)):
            found = [p for p in points if wanted(p)]
            if found:
                x = np.asarray(found[0][:3], float) - origin
                x[periodic] -= box[periodic]*np.rint(x[periodic]/box[periodic])
                target[k] = x
    return sites, places


def single_cut_coverage(cascade, lines_data, loop, budget, cid=None):
    """Rows of one translation through the footprint of one cut: displaced once, no hole.

    With ``cid`` (rows of a c+a translation) the row of a line is named by its lattice site, at least
    ROW_ONE_SURFACE of the rows must be displaced once, and the places of the surviving interstitials must form
    one surface: rows that are neighbours across the translation and hold their places within ROW_TEAR_B |b|
    along it are linked, and the largest linked set must hold ROW_ONE_SURFACE of the rows."""
    from scipy.spatial import cKDTree
    from shapely.geometry import Polygon, Point

    a = float(cascade['lat_param'])
    b = np.asarray(budget['vector_A'])
    axis = b / np.linalg.norm(b)
    e = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    e /= np.linalg.norm(e)
    basis = np.array([e, np.cross(axis, e)])
    rim = np.asarray(loop['points'])
    origin = rim[:-1].mean(0)
    box = np.asarray(cascade['box'][:3])
    periodic = box > 0
    members = [l for l in lines_data['lines'] if 'del' not in l and 'parent' not in l]
    starts = np.asarray([l['eq'].r for l in members], float)
    delta = np.asarray([l['eq'].r2 for l in members], float) - starts
    delta[:, periodic] -= box[periodic]*np.rint(delta[:, periodic]/box[periodic])
    near = starts + .5*delta - origin
    near[:, periodic] -= box[periodic]*np.rint(near[:, periodic]/box[periodic])
    places = near
    if cid is not None:
        near, places = _site_rows(cascade, cid, members, origin, near)
    xy = near @ basis.T/a
    tree = cKDTree(xy)
    repeated = tree.query_pairs(.25 if cid is None else ROW_SAME_A, output_type='ndarray')
    # Stacked cuts on the same lattice column count separately even when
    # registration gives the two column positions slightly different offsets.
    apart = (abs((places[repeated[:,0]]-places[repeated[:,1]]) @ axis) > .5*np.linalg.norm(b)) if len(repeated) else np.zeros(0, bool)
    # Which atoms of a relaxed c+a row count as surviving is not exact row by row, so a few rows hold two;
    # a second cut over part of the first holds many.
    doubles = bool(apart.any()) if cid is None else bool(apart.sum() > (1-ROW_ONE_SURFACE)*len(members))
    # Without a fitted surface (a flat cut) the share is that of the rows along the translation.
    surface = loop.get('rim_surface')
    surface_share = (surface['member_rows'] if surface else budget.get('member_votes', len(members)))/len(members)
    if not surface and budget.get('basis') in ('pair_field', 'pair_field_majority'):
        surface_share = budget['pair_share']
    result = dict(supported=False, repeated_column=bool(doubles), fitted_share=float(surface_share))
    if cid is not None:
        result['rows_displaced_twice'] = int(apart.sum())
    footprint = Polygon((rim-origin) @ basis.T/a)
    if doubles or surface_share < .9 or not footprint.is_valid or footprint.area <= 0:
        return result
    x0,y0,x1,y1 = footprint.bounds
    # Sub-lattice sampling excludes a hole or an extended unsupported seam.
    grid = np.mgrid[x0:x1+.5:.5,y0:y1+.5:.5].reshape(2,-1).T
    inside = [pt for pt in grid if footprint.contains(Point(pt))]
    if not inside:
        return result
    gap = float(np.max(tree.query(inside)[0]))
    result.update(max_gap_A=gap*a, supported=gap <= 1.)
    if cid is not None and result['supported']:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        pairs = tree.query_pairs(ROW_NEIGHBOUR_A, output_type='ndarray')
        along = places @ axis
        if len(pairs):
            pairs = pairs[abs(along[pairs[:, 0]]-along[pairs[:, 1]]) <= ROW_TEAR_B*np.linalg.norm(b)]
        n = len(members)
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else coo_matrix((n, n))
        share = float(np.bincount(connected_components(graph, directed=False)[1]).max()/n)
        result.update(one_surface_share=share, supported=share >= ROW_ONE_SURFACE)
    return result


def _polynomial(xy, order):
    """A polynomial graph and its two first derivatives use the same coefficients."""
    x, y = xy.T
    powers = [(i, d-i) for d in range(order+1) for i in range(d+1)]
    design = np.column_stack([x**i * y**j for i, j in powers])
    dx = np.column_stack([i*x**max(i-1, 0)*y**j for i, j in powers])
    dy = np.column_stack([j*x**i*y**max(j-1, 0) for i, j in powers])
    return design, dx, dy


def _hinge_basis(xy, axis, offset):
    side = xy @ axis - offset
    on = side > 0
    one = np.ones(len(xy))
    zero = np.zeros(len(xy))
    return (np.column_stack((one, xy, np.maximum(0, side))),
            np.column_stack((zero, one, zero, axis[0]*on)),
            np.column_stack((zero, zero, one, axis[1]*on)))


def _train_surface(xy, z, order):
    # A hinge consists of two planes with a shared height on their straight
    # crease. Infer its location and orientation anew in each training fold.
    if order == 'hinge':
        best = None
        for angle in np.arange(24)*np.pi/24:
            axis = np.array([np.cos(angle), np.sin(angle)])
            distance = xy @ axis
            offsets = np.r_[0., np.quantile(distance, [.25, .375, .5, .625, .75])]
            for offset in np.unique(offsets):
                design = np.column_stack((np.ones(len(z)), xy, np.maximum(0, distance-offset)))
                coeff, _, rank, _ = np.linalg.lstsq(design, z, rcond=None)
                if rank != 4:
                    continue
                residual = np.mean((design @ coeff-z)**2)
                if best is None or residual < best[0]:
                    best = residual, coeff, (axis, offset)
        return (best[1], best[2]) if best is not None else None
    design = _polynomial(xy, order)[0]
    if order == 4 and len(z) < 6*design.shape[1]:
        return None
    coeff, _, rank, _ = np.linalg.lstsq(design, z, rcond=None)
    return (coeff, None) if rank == design.shape[1] else None


def _basis(xy, order, crease):
    return _hinge_basis(xy, *crease) if crease is not None else _polynomial(xy, order)


def _heldout(xy, z, sectors, order):
    errors = []
    for k in range(4):
        train = sectors != k
        fit = _train_surface(xy[train], z[train], order)
        if fit is None:
            return None
        coeff, crease = fit
        design = _basis(xy[~train], order, crease)[0]
        errors.extend(z[~train] - design @ coeff)
    return float(np.sqrt(np.mean(np.square(errors))))


def _rim_samples(points, origin, basis, a, crease):
    samples = []
    for point, edge in zip(points, np.diff(points, axis=0)):
        count = int(np.ceil(np.linalg.norm(edge)/(1.5*a)))
        if not count:
            continue
        fractions = np.arange(count)/count
        if crease is not None:
            axis, offset = crease
            side = ((point-origin) @ basis.T/a) @ axis - offset
            delta = (edge @ basis.T/a) @ axis
            if delta:
                crossing = -side/delta
                if 1.e-7 < crossing < 1-1.e-7 and np.min(abs(fractions-crossing)) > 1.e-7:
                    fractions = np.sort(np.append(fractions, crossing))
        samples.append(point + fractions[:, None]*edge)
    return ((np.vstack(samples)-origin) @ basis.T/a) if samples else None


def _sectors(xy):
    # A translation by a box vector must not send a row exactly on a sector
    # boundary into the adjacent fold because of round-off.
    sector_xy = xy.round(10)
    angle = np.arctan2(sector_xy[:, 1], sector_xy[:, 0]) * 4/np.pi
    return np.floor(angle.round(10)).astype(int) % 4


def fit_rim_surface(points, anchors, normal, a):
    """Read a supported single-valued surface from individual displacement rows.

    Prefer the quadratic for a smooth bend. If it misses the held-out regions,
    try two planes with a shared crease, then a smooth fourth-order graph with
    enough independent rows. All use the same predictive and coverage tests.
    """
    from scipy.spatial import cKDTree
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    e = np.cross(n, np.eye(3)[np.argmin(abs(n))])
    e /= np.linalg.norm(e)
    basis = np.array([e, np.cross(n, e), n])
    origin = points[:-1].mean(axis=0)
    cloud = (anchors - origin) @ basis.T / a
    _, distinct = np.unique(cloud.round(7), axis=0, return_index=True)
    unique = cloud[distinct]
    if len(unique) < 24:
        return None
    xy, z = unique[:, :2], unique[:, 2]
    sectors = _sectors(xy)
    if min(np.bincount(sectors, minlength=4)) < 3:
        return None
    planar = _heldout(xy, z, sectors, 1)
    if planar is None or planar < .15:
        return None
    tree = cKDTree(xy)
    for order, model in ((2, 'quadratic_row_surface'), ('hinge', 'two_planes_shared_crease'),
                         (4, 'quartic_row_surface')):
        fitted = _train_surface(xy, z, order)
        if fitted is None:
            continue
        coeff, crease = fitted
        design = _basis(xy, order, crease)[0]
        if np.sqrt(np.mean((z - design @ coeff)**2)) > .5:
            continue
        rms = _heldout(xy, z, sectors, order)
        if rms is None or planar-rms < .15 or rms > .5:
            continue
        uv = _rim_samples(points, origin, basis[:2], a, crease)
        if uv is None or np.max(tree.query(uv, k=3)[0][:, -1]) > 2.5:
            continue
        h = _basis(uv, order, crease)[0] @ coeff
        plane = np.column_stack([np.ones(len(uv)), uv])
        warp = h - plane @ np.linalg.lstsq(plane, h, rcond=None)[0]
        if np.ptp(warp) < .5:
            continue
        curved = origin + a*(uv @ basis[:2] + h[:, None]*n)
        _, dx, dy = _basis(.5*(uv + np.roll(uv,-1,axis=0)), order, crease)
        slopes = np.column_stack([dx @ coeff, dy @ coeff])
        normals = n - slopes @ basis[:2]
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        return (np.vstack([curved, curved[0]]), normals,
                dict(model=model, source='displacement_row_midpoints', member_rows=len(unique),
                     heldout_plane_rms_A=planar*a, heldout_surface_rms_A=rms*a,
                     warp_range_A=float(np.ptp(warp)*a)))
    return None
