import numpy as np
import pytest

from portrait_code_strength import affine_code_path


def test_affine_path_matches_integer_scan_including_ties_and_negative_strengths():
    rng = np.random.default_rng(121)
    for _ in range(25):
        intercept = rng.integers(-25, 26, (17, 19), dtype=np.int32)
        direction = rng.integers(-30, 31, intercept.shape, dtype=np.int32)
        expected = np.stack([(64*intercept + i*direction).argmax(axis=1) for i in range(-64, 129)])
        np.testing.assert_array_equal(affine_code_path(intercept, direction, -64, 128, denominator=64), expected)
    # A line that wins only at the exact crossing must survive enumeration.
    rows = np.array([[0, 0, 0], [2, 2, 2]], dtype=np.int64)
    slopes = np.array([[0, -1, 1], [0, -1, 1]], dtype=np.int64)
    np.testing.assert_array_equal(affine_code_path(rows, slopes, -1, 1, denominator=1), [[1,1],[0,0],[2,2]])


def test_affine_code_path_constant_empty_and_overflow():
    a = np.array([[4, 1], [0, 3]], dtype=np.int64)
    np.testing.assert_array_equal(affine_code_path(a, a*0, 1, 1, denominator=10), [[0,1]])
    assert affine_code_path(a[:0], a[:0], 0, 2, denominator=1).shape == (3, 0)
    with pytest.raises(ValueError, match="int64"):
        affine_code_path(a + 2**60, a, -10, 30, denominator=32)
