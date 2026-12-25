"""ctypes access to AnuVikar's native HCP field measurement (hcpField.cpp).

Product path: AnuVikar measures the frame it read (capture mode 3) and prints
``hcp_field`` in its JSON. The product consumes the measured fields and releases
the native frame. ``run_field`` runs the same native core on caller-supplied
atoms for validation against the Python reference.
"""
import json
from ctypes import POINTER, c_char_p, c_double, c_int, c_long, c_size_t, cdll

import numpy as np

_LIBS = {}


def load(path):
    lib = _LIBS.get(path)
    if lib is None:
        lib = cdll.LoadLibrary(str(path))
        lib.pyHcpFieldConfig.argtypes = [c_int, c_int]
        lib.pyHcpFieldConfig.restype = None
        lib.pyHcpFieldRun.argtypes = [POINTER(c_double), c_size_t, POINTER(c_double), POINTER(c_double),
                                      POINTER(c_double), POINTER(c_double), c_size_t, c_int,
                                      POINTER(c_double), c_size_t, POINTER(c_double)]
        lib.pyHcpFieldRun.restype = c_char_p
        lib.pyHcpCropCount.restype = c_size_t
        lib.pyHcpCropRows.restype = POINTER(c_long)
        lib.pyHcpCropXyz.restype = POINTER(c_double)
        lib.pyHcpPhaseSample.argtypes = [POINTER(c_double), c_size_t, c_double, c_double, POINTER(c_double)]
        lib.pyHcpPhaseSample.restype = c_int
        lib.pyHcpFieldRelease.restype = None
        _LIBS[path] = lib
    return lib


def available(lib):
    return all(hasattr(lib, name) for name in ('pyHcpFieldConfig', 'pyHcpFieldRun', 'pyHcpPhaseSample'))


def _ptr(array):
    return array.ctypes.data_as(POINTER(c_double))


def run_field(lib, positions, box_min, lengths, unit, seeds=None, mode=1, sites=None, lattice_origin=None):
    """Validation entry: native measurement on given atoms (Cartesian, Å).

    seeds: (n, 4) array of x, y, z, cluster id. mode 0 reproduces the whole-box
    Python reference; mode 1 uses windows around the seeds. lattice_origin:
    Cartesian position of a lattice site; anchors every sampling lattice in
    product modes (the product passes AnuVikar's own origin).
    """
    p = np.ascontiguousarray(positions, dtype=float).reshape(-1, 3)
    s = np.ascontiguousarray(np.zeros((0, 4)) if seeds is None else seeds, dtype=float).reshape(-1, 4)
    b0, L, u = (np.ascontiguousarray(x, dtype=float) for x in (box_min, lengths, unit))
    st = None if sites is None else np.ascontiguousarray(sites, dtype=float).reshape(-1, 6)
    o = None if lattice_origin is None else np.ascontiguousarray(lattice_origin, dtype=float)
    raw = lib.pyHcpFieldRun(_ptr(p), len(p), _ptr(b0), _ptr(L), _ptr(u), _ptr(s), len(s), int(mode),
                            None if st is None else _ptr(st), 0 if st is None else len(st),
                            None if o is None else _ptr(o))
    return json.loads(raw.decode())


def crop(lib):
    """Atoms retained near candidate spans: (input row numbers, Cartesian xyz)."""
    n = lib.pyHcpCropCount()
    if not n:
        return np.zeros(0, int), np.zeros((0, 3))
    rows = np.ctypeslib.as_array(lib.pyHcpCropRows(), shape=(n,)).astype(int).copy()
    xyz = np.ctypeslib.as_array(lib.pyHcpCropXyz(), shape=(3 * n,)).copy().reshape(n, 3)
    return rows, xyz


def phase_sample(lib, points, shift, width):
    """The four reciprocal phase components at points (absolute frame)."""
    pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
    out = np.zeros(8 * len(pts))
    if not len(pts) or not lib.pyHcpPhaseSample(_ptr(pts), len(pts), float(shift), float(width), _ptr(out)):
        raise RuntimeError('native HCP field is not retained')
    v = out.reshape(len(pts), 4, 2)
    return (v[..., 0] + 1j * v[..., 1]).T


def release(lib):
    lib.pyHcpFieldRelease()
