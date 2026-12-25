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
