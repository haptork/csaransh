"""Family-level evidence for HCP traces whose whole Burgers vector is unresolved.

A trace can keep no signed Burgers vector and still have its family fixed by what was measured on it:
  - a contour whose members read the half-step cleanly (the vector is withheld only by the perfect-only mode);
  - a contour of which every member reads a half-step 1/6<20-23>, of whatever variant: the family is c/2+p,
    the variant is not decided;
  - a rim stretch of which every rim column carries the content of one standard family and keeps that
    content when a tenth of the defects is left out (``robust_content`` at least FAMILY_ROBUST, the level
    that names a variant). A record without that measurement is not assigned;
  - a rim stretch whose rim columns hold two or more defects each, so that the column sum is no standard
    vector, while every one of those defects reads the same half-step (``rim_member_steps``): the stretch is
    that half-step's family, as two or more such steps that share a column, on the same robustness condition.
    Where the defects of the columns read two different half-steps the label names both and no family is
    assigned.
Such a trace is reported under that family (``assigned`` True, ``label`` = the family, ``scope`` = what the
reading rests on). The vector stays unassigned: burgers_type and the segment class are not changed.

Owner, 10 December 2026: a trace is presented as what it reads, under a named class, never as "tentative" or
"unassigned". Every class used here is a defect of the hcp literature: <a> = 1/3<11-20>, the Shockley partial
p = 1/3<10-10>, the faulted basal loops c/2 = 1/2[0001] and c/2+p = 1/6<20-23>, c = [0001], c+a = 1/3<11-23>
and its partial (c+a)/2 = 1/6<11-23>. So:
  - a contour whose members and resultant point to one family is that family; how strong the reading is stays
    in ``scope`` and ``basis`` (below the member count of a standard assignment, one rim column, robustness);
  - a rim stretch whose columns hold two different half-steps is reported under the half-step that holds more
    of its interstitials, and ``shares_with`` names the other;
  - a rim stretch whose columns agree on one family in two thirds of the columns or more is that family;
  - a rim on a prism plane takes the family of its composite's reading (the basal columns cannot localise a
    vector there, the atoms of the object are the same);
  - a division between two c/2+p domains whose p differ is 2p = 2/3<10-10>, the difference of the two faults.
  - a rim stretch whose columns hold several families is the one that holds most columns, ``shares_with`` names
    the rest; c+p is the sum of the two faulted-loop vectors c/2 and c/2+p in one column, reported as c+p.
Only a trace with no reading at all keeps a label without a family.
"""

from collections import Counter

STANDARD_FAMILIES = ('a', 'p', 'c', 'c/2', 'c/2+p', 'c+a')
# A rim column with half of a full c+a step. Reported as the partial (c+a)/2 = 1/6<11-23> with its parent c+a
# (owner, 9 December 2026: keep both). One column cannot tell a literal (c+a)/2 partial from two complementary
# c/2+p partials that share the column: their basal parts at +30 and -30 degrees average to a/2 along the parent.
PARTIAL_PARENT = {'(c+a)/2': 'c+a'}
PARTIAL_ALTERNATIVE = {'(c+a)/2': 'two complementary c/2+p partials sharing the column'}
FAMILY_ROBUST = 0.7        # as COMPOSITE_ROBUST in composite_caps


def contour_class(annotation):
    """Keep the scope of a member or resultant reading in its reporting label."""
    a = annotation or {}
    status = a.get('status')
    family = a.get('family')
    if status == 'partial_outside_mode' and family:
        return dict(label=family, family=family, basis=status, scope='member reading', assigned=True)
    members = a.get('members')
    halves = a.get('half_step_members', a.get('halfStepMembers'))
    if status in ('tentative_half_step', 'member_direction_distribution') and members and members == halves:
        return dict(label='c/2+p', family='c/2+p', basis=status, assigned=True,
                    scope='every member reads a half-step; variant not decided')
    if status in ('tentative_half_step', 'tentative_c', 'tentative_ca') and family:
        return dict(label=family, family=family, basis=status, assigned=True,
                    scope='members and their resultant; fewer members than a standard assignment asks')
    if status == 'member_direction_distribution' and family:
        return dict(label=family, family=family, basis=status, assigned=True,
                    scope='nearest parent of the bond classes; the members read several directions')
    return dict(label='Insufficient directional evidence', family=None, basis='insufficient_evidence')


# Squared in-plane length in units of a²/12 and axial length in units of c/2.
_COLUMN_FAMILY = {
    (0, 4): 'p', (0, 12): 'a', (1, 0): 'c/2', (1, 4): 'c/2+p',
    (1, 3): '(c+a)/2', (2, 0): 'c', (2, 4): 'c+p', (2, 12): 'c+a',
}


# Half-step carried by one interstitial of a defect, by the lattice direction its axis reads.
_MEMBER_STEP = {'c': 'c/2', 'ca': '(c+a)/2', 'h': 'c/2+p'}
# Column contents that are a sum of steps and no standard family: the members are read one by one.
STACKED_COLUMNS = ('other', 'c+p')


def member_steps(members):
    """Count the interstitials of some columns by the half-step each carries; vacancies are counted apart.

    ``members``: (reading, interstitials, is_vacancy) per defect; the reading is 'c', 'ca<k>' or 'h<k>'."""
    counts = Counter()
    for name, n, vacancy in members:
        step = 'vacancy' if vacancy else _MEMBER_STEP.get('c' if name == 'c' else name[:2] if name.startswith('ca') else name[:1])
        counts[step or 'unread'] += abs(int(n))
    return dict(sorted(counts.items()))


def member_signature(steps):
    """The half-steps present in a column, as one label (cuts a rim where the members change)."""
    return '+'.join(sorted(steps))


def column_family(key):
    """Family of one rim column from the magnitude of its axial and basal steps, 'other' outside the table."""
    z, u, v = key
    return _COLUMN_FAMILY.get((abs(z), u*u + v*v - u*v), 'other')


def column_counts(keys):
    """Count distinct rim columns by the magnitude of their axial and basal steps."""
    counts = Counter()
    for z, u, v in keys:
        counts[_COLUMN_FAMILY.get((abs(z), u*u + v*v - u*v), 'other')] += 1
    return dict(sorted(counts.items()))


def reading_family(annotation):
    """The one family a composite's reading gives to a rim the basal columns cannot localise (a rim on a prism
    plane). Where the pair field and the bond classes name different parents (c and a c+a), the pair field is
    taken: it is the displacement of the atoms, the bond classes average half-steps of two levels."""
    ann = annotation or {}
    if ann.get('status') == 'c_ca_composite':
        pair = ann.get('pair_parent') or ann.get('pairParent')
        return None if not pair else 'c' if pair == '<c>' else 'c+a'
    family = ann.get('family')
    return family if family in STANDARD_FAMILIES or family in PARTIAL_PARENT else None


def segment_class(segment, composite):
    """Report local evidence without extending a neighbouring assignment over a gap."""
    if composite.get('registry') or composite.get('kind') == 'vacancy registry region':
        return dict(label='Registry-shifted vacancy rim', family=None, basis='vacancy_registry')
    if segment.get('role') == 'division' and segment.get('name', '').startswith('two p steps'):
        # the border between two c/2+p domains whose basal shears are opposite: b = 2p = 2/3<10-10>
        return dict(label='2p', family='2p', basis='difference_between_domains', assigned=True,
                    scope='border between two c/2+p domains of opposite basal shear')
    if segment.get('between') is not None:
        return dict(label='Gap between half-step domains', family=None, basis='no_local_patch')
    if 'prismatic' in (segment.get('reading_reason') or '').lower() or (
            (composite.get('fitted_plane') or {}).get('family') or '').lower().startswith('prism'):
        family = composite.get('reading_family')
        if family:
            return dict(label=family, family=family, basis='projection_limit', assigned=True,
                        scope='rim on a prism plane; family of the composite reading')
        return dict(label='Prismatic rim (local vector unresolved)', family=None, basis='projection_limit')
    counts = segment.get('rim_column_counts') or {}
    n = sum(counts.values())
    if n:
        family, votes = max(counts.items(), key=lambda item: (item[1], item[0] != 'other'))
        robust = segment.get('robust_content')
        firm = robust is not None and robust >= FAMILY_ROBUST
        note = '' if firm else ('; robustness not measured' if robust is None
                                else '; content changes when a tenth of the defects is left out')
        scope = 'one rim column' if n == 1 else 'rim columns'

        def named(label, basis, scope, **more):
            out = dict(label=label, family=label, basis=basis, assigned=True, scope=scope + note, **more)
            if label in PARTIAL_PARENT:
                out.update(parent=PARTIAL_PARENT[label], alternative=PARTIAL_ALTERNATIVE[label])
            return out

        if votes == n and (family in STANDARD_FAMILIES or family in PARTIAL_PARENT) and firm:
            return named(family, 'column_content', scope)
        steps = segment.get('rim_member_steps') or {}
        if votes == n and family in STACKED_COLUMNS and steps:
            # the column sum is no standard vector: what do the defects of these columns read, one by one?
            half = sorted((k for k in steps if k in _MEMBER_STEP.values()), key=lambda k: (-steps[k], k))
            if len(steps) == 1 and half:
                return named(half[0], 'member_steps', f'{scope} holding two or more {half[0]} steps each; every '
                             f'defect reads {half[0]}', column_content=family)
            if half:
                # half-steps of two kinds, or a vacancy beside them: the stretch is the half-step that holds
                # more of its interstitials, and the other is named beside it
                return named(half[0], 'member_steps', f'{scope} shared by ' + ' and '.join(sorted(steps)) + ' steps',
                             column_content=family, shares_with=half[1:])
        if family != 'other':
            if votes == n:
                return named(family, 'column_content', scope)
            others = sorted(k for k in counts if k != family)
            share = 'rim column majority' if 3*votes >= 2*n else 'largest share of the rim columns'
            return named(family, 'column_content', share, shares_with=others)
        return dict(label='Nonstandard rim-column content', family=None, basis='column_content')
    return dict(label='Insufficient local vector evidence', family=None, basis='insufficient_evidence')


def classify_loop(loop):
    if loop.get('burgers_type') == 'undetermined':
        loop['burgers_evidence_class'] = contour_class(loop.get('burgers_annotation'))
    else:
        loop.pop('burgers_evidence_class', None)
    composite = loop.get('composite') or {}
    if composite and reading_family(loop.get('burgers_annotation')):
        composite['reading_family'] = reading_family(loop.get('burgers_annotation'))
    for segment in composite.get('segments', []):
        if segment.get('cls') == 'unresolved':
            segment['burgers_evidence_class'] = segment_class(segment, composite)


def net_shift(loop):
    """Net basal shift of a two-layer contour in units of a: 0 is <c>, 1 is <c+a>.

    Measured twice, from the half-step members (bond classes) and from the displaced atom-site pairs. Returns the
    measurements that exist: dict(members=..., pairs=...)."""
    import math
    reading = loop.get('burgers_reading') or {}
    e3 = reading.get('e3') or {}
    out = {}
    if e3.get('t_over_a') is not None:
        out['members'] = float(e3['t_over_a'])
    angle = dict((k, v) for k, v in reading.get('e1_angles') or []).get('<c>')
    if angle is not None and e3.get('b'):
        c_over_a = abs(float(e3['b'][2])) * out['members'] / max(math.hypot(*e3['b'][:2]), 1e-9) if out.get('members') else None
        if c_over_a:
            out['pairs'] = c_over_a * math.tan(math.radians(float(angle)))
    return out


def likely_family(loop, half_share=None):
    """The most likely family of a contour that keeps no single Burgers vector, with a percentage.

    One extra basal layer (hcp_layer_patches): the faulted loop c/2+p. The percentage is the share of its readings
    that are half-steps 1/6<20-23>.
    Two layers: the net basal shift lies between <c> (0) and <c+a> (1). The nearer one is named, 'dissociated' when
    most members are half-steps, and the percentage is how far the shift lies towards it. It is a position between
    the two perfect vectors, not a probability. ``agree`` tells whether both measurements name the same family."""
    reading = loop.get('burgers_reading') or {}
    if loop.get('burgers_method') == 'layer_patch_domains' or loop.get('layer_patch'):
        n = int((loop.get('parent_resultant') or {}).get('members') or (loop.get('layer_patch') or {}).get('n_readings') or 0)
        return dict(family='c/2+p', label='c/2+p', percent=None if half_share is None else round(100 * half_share),
                    readings=n, basis='one_layer_half_steps')
    annotation = loop.get('burgers_annotation') or {}
    if annotation.get('status') in ('tentative_half_step', 'partial_outside_mode') and annotation.get('family'):
        return dict(family=annotation['family'], label=annotation['family'],
                    percent=None if half_share is None else round(100 * half_share),
                    readings=int(annotation.get('members') or 0), basis='member_half_steps')
    shift = net_shift(loop)
    if not shift:
        family = contour_class(annotation).get('family') or reading_family(annotation)
        return dict(family=family, label=family, percent=None, readings=0, basis='nearest_parent') if family else None
    values = [min(max(v, 0.0), 1.0) for v in shift.values()]
    x = sum(values) / len(values)
    family = 'c+a' if x > 0.5 else 'c'
    e3 = reading.get('e3') or {}
    split = 2 * int(e3.get('n_half_steps') or 0) > int(e3.get('n') or 0)
    return dict(family=family, label=('dissociated ' if split else '') + '<' + family + '>', percent=round(100 * max(x, 1 - x)),
                net_shift_over_a={k: round(v, 3) for k, v in shift.items()}, agree=len({v > 0.5 for v in values}) == 1,
                readings=int(e3.get('n') or 0), basis='net_shift')


def annotate_likely(cascade):
    """Write ``burgers_likely`` on every contour without a single assigned vector. Types and lengths stay."""
    from .hcp_layer_patches import cluster_readings, contour_readings
    from .lines_misc import get_parent_table
    table = get_parent_table(cascade)
    if table is None or not table.zigzag_rows:
        return
    for cid, group in (cascade.get('loops') or {}).items():
        readings = None
        for loop in group:
            loop.pop('burgers_likely', None)
            if loop.get('burgers_type') not in ('||#', 'undetermined', 'c-type, transformed'):
                continue
            if readings is None:
                readings = cluster_readings(cascade, cid, table) if cid in (cascade.get('clusters') or {}) else []
            named = [m for m in contour_readings(loop, readings) if m[1]]
            half = sum(bool(table.is_variant(m[1])) for m in named)
            out = likely_family(loop, half / len(named) if named else None)
            if out:
                loop['burgers_likely'] = out


def report_sizes(cascade):
    """Set ``component_size`` of an HCP interstitial contour to its extra atoms: the surviving interstitials among its
    own atoms, at most the net content of the cluster. The line count minus attached sites is too low, or negative,
    where most rows carry displaced pairs. Runs after every rule that reads the size, so it changes only the report."""
    if cascade.get('structure') != 'hcp' or not cascade.get('coords'):
        return
    rows = cascade['coords']
    for cid, group in (cascade.get('loops') or {}).items():
        net = (cascade.get('cluster_sizes') or {}).get(cid)
        for loop in group:
            if loop.get('loop_type') != 'interstitial' or loop.get('component_size') is None:
                continue
            atoms = sum(1 for i in {int(i) for i in loop.get('coord_indices') or []}
                        if rows[i][3] == 1 and len(rows[i]) > 5 and rows[i][5] == 1)
            if net is not None:
                atoms = min(atoms, max(int(net), 0))
            if atoms > loop['component_size']:
                loop['component_size'] = atoms
