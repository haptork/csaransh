"""Reference palette and labels from the SAVI Studio comparison and statistics modules."""

HCP_FAMILY_COLOURS = {
    'a':'#8e5eaa', 'c':'#346d9a', 'c+a':'#467566', 'p':'#8c6c9a',
    'c/2':'#448276', 'c/2+p':'#a66c34', 'c+p':'#a3506a', 'Unassigned Burgers family':'#817062',
}


def comparison_family(obj, structure):
    family = obj.get('burgersType') or obj.get('displayFamily') or obj.get('displayOrientation') or 'unknown'
    if str(structure).lower() != 'hcp':
        return family
    if obj.get('burgersEvidenceClass'):
        return obj['burgersEvidenceClass']['label']
    if family == 'undetermined' and obj.get('burgersAnnotation'):
        from savi.hcp_family_evidence import contour_class
        return contour_class(obj['burgersAnnotation'])['label']
    if family.casefold() in {'unresolved', 'undetermined', 'unknown', 'other', 'unclassified', 'unclassified hcp vector'}:
        return 'Unassigned Burgers family'
    return {'<0001>':'c', '1/3<11-20>':'a', '1/3<11-23>':'c+a', '1/6<20-23>':'c/2+p',
            '1/6<20-23> (numeric c/2+p)':'c/2+p', '1/2<0001> (numeric partial)':'c/2',
            '1/3<10-10> (basal partial)':'p', '1/3<10-10>':'p'}.get(family, family)


COMPOSITE_READING = {'member_field_only': 'Member field only', 'c_dominated_composite': 'Mixed (c-dominated)', 'ca_dominated_composite': 'Mixed (c+a-dominated)',
                     'c_ca_composite': 'Mixed (c and c+a)', 'two_ca_composite': 'Mixed (two c+a)'}
