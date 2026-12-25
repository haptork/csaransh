"""Readers for AnuVikar's HCP row-assignment provenance (cascade['row_assignment'])."""


def accepted_axes(cascade):
    """Axes ('c', 'c+a_0'..'c+a_5') of the regions AnuVikar re-assigned."""
    rec = cascade.get('row_assignment') or {}
    return {r.get('axis') for r in rec.get('regions', ()) if r.get('accepted')}


def c_regions_reassigned(cascade):
    return 'c' in accepted_axes(cascade)


def ca_rows_reassigned(cascade):
    return any(str(a).startswith('c+a') for a in accepted_axes(cascade))
