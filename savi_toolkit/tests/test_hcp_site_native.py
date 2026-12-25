"""Shared FCC/HCP jump and native AnuVikar nearest-site assignment."""

import ctypes as ct
import os

import numpy as np
import pytest


@pytest.fixture(scope="module")
def site_lib():
    path = os.environ.get("ANUVIKAR_LIB")
    if not path:
        pytest.skip("Set ANUVIKAR_LIB to a rebuilt AnuVikar library")
    lib = ct.CDLL(path)
    if not hasattr(lib, "pyHcpSiteVersion"):
        pytest.skip("This AnuVikar predates the site API")
    assert lib.pyHcpSiteVersion() == 1
    real = np.ctypeslib.ndpointer(np.float64, 2, flags="C_CONTIGUOUS")
    keys = np.ctypeslib.ndpointer(np.int32, 2, flags="C_CONTIGUOUS")
    common = [ct.c_size_t, real, ct.c_double, ct.c_double]
    lib.pyHcpSiteKeys.argtypes = common + [keys]
    lib.pyHcpSiteJump.argtypes = common + [real]
    return lib


def test_hcp_addoffset_brute(site_lib):
    from scipy.spatial import cKDTree

    unit = np.array([3.1, 3.1 * np.sqrt(3), 5.08])
    cells = np.indices((17, 17, 17)).reshape(3, -1).T - 8
    basis = np.array([[0, 0, 0], [3, 1, 3], [3, 3, 0], [0, 4, 3]]) / 6
    X = ((cells[:, None] + basis) * unit).reshape(-1, 3)
    x = np.random.default_rng(28).uniform(-6, 6, (5000, 3)) * unit
    x[:3] = [unit, -unit, [0, 0, 0]]
    out = np.empty(x.shape, np.int32)
    assert site_lib.pyHcpSiteKeys(len(x), x, unit[0], unit[2], out)
    np.testing.assert_allclose(
        np.linalg.norm(x - out * unit / 6, axis=1), cKDTree(X).query(x)[0], atol=1e-12
    )
    x[0, 0] = np.nan
    assert not site_lib.pyHcpSiteKeys(len(x), x, unit[0], unit[2], out)


def test_unequal_populations_and_missing_depth(site_lib):
    rows = np.array(
        [
            [1, 1, 0, 2],
            [1, 3, 0, 4],
            [-1, 1, 2, 3],
            [2, 1, 1, 1],
            [0, 50, 50, 50],
            [3, 2, 0, 1],
            [-3, 0, 0, -1],
        ],
        float,
    )
    dest = np.empty((3, 5))
    assert site_lib.pyHcpSiteJump(len(rows), rows, 1.0, 0.28, dest)
    np.testing.assert_allclose(
        dest, [[2, 1, 1, -2, 0], [1, 0, 0, 0, 0], [1, 1, 2, 0, 2]]
    )
    assert not site_lib.pyHcpSiteJump(len(rows), rows, 1.0, 0.6, dest)
