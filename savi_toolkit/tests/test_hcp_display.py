"""Display paths of HCP composites (savi.hcp_display): smooth, shared junctions, measured geometry untouched."""
import copy

import numpy as np

from savi.hcp_display import smooth_composite

A = 3.234


def _square(box=None, shift=(0.0, 0.0, 0.0)):
    """A 20 A square outline in four rim pieces (one per side, kinked), and one division across it."""
    corners = np.array([[0, 0, 0], [20, 0, 0], [20, 20, 0], [0, 20, 0], [0, 0, 0]], float) + shift
    rims = []
    for a, b in zip(corners[:-1], corners[1:]):
        f = np.linspace(0, 1, 21)[:, None]                               # stations 1 A apart
        pts = a + f * (b - a)
        pts[1:-1, 2] += 0.4 * (-1) ** np.arange(19)                        # sub-lattice zigzag
        if box is not None:
            pts = pts % box
        rims.append(dict(role='rim', cls='half', length=float(np.linalg.norm(b - a)), points=pts.tolist()))
    div = np.array([[10, 0, 0], [10, 7, 0.4], [10, 13, -0.4], [10, 20, 0]], float) + shift
    if box is not None:
        div = div % box
    return dict(segments=rims + [dict(role='division', cls='p', length=20.0, points=div.tolist())])


def test_rim_pieces_share_junctions_and_keep_measured_points():
    comp = _square()
    before = copy.deepcopy(comp)
    assert smooth_composite(comp, A) == 5
    rims = [s for s in comp['segments'] if s['role'] == 'rim']
    for k, seg in enumerate(rims):
        nxt = rims[(k + 1) % len(rims)]
        assert np.allclose(seg['display_points'][-1], nxt['display_points'][0])
        assert seg['points'] == before['segments'][k]['points'] and seg['length'] == before['segments'][k]['length']
        assert len(seg['display_points']) > len(seg['points'])
    # the kinks are averaged out: the drawn rim stays within a fraction of a lattice step of the outline plane
    drawn = np.vstack([s['display_points'] for s in rims])
    assert np.abs(drawn[:, 2]).max() < 0.1                             # from 0.4


def test_a_division_ends_on_the_drawn_rim():
    comp = _square()
    smooth_composite(comp, A)
    rims = np.vstack([s['display_points'] for s in comp['segments'] if s['role'] == 'rim'])
    div = np.asarray(comp['segments'][-1]['display_points'])
    for end in (div[0], div[-1]):
        assert np.linalg.norm(rims - end, axis=1).min() < 0.6       # on the drawn path, between its stations


def test_existing_display_paths_are_kept():
    comp = _square()
    comp['segments'][0]['display_points'] = [[0, 0, 0], [1, 1, 1]]
    assert smooth_composite(comp, A) == 0
    assert comp['segments'][0]['display_points'] == [[0, 0, 0], [1, 1, 1]]


def test_across_the_periodic_boundary():
    box = np.array([50.0, 50.0, 50.0])
    plain, wrapped = _square(), _square(box=box, shift=(-10.0, -10.0, 0.0))
    smooth_composite(plain, A)
    smooth_composite(wrapped, A, box)
    for a, b in zip(plain['segments'], wrapped['segments']):
        P, Q = np.asarray(a['display_points']), np.asarray(b['display_points'])
        d = Q - P - np.array([-10.0, -10.0, 0.0])
        d -= box * np.round(d / box)
        assert np.abs(d).max() < 1e-3
