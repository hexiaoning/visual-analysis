import numpy as np
import pytest

from portrait_measured_code_path import interpolate_code_responses


def test_path_interpolation_uses_code_distance_and_keeps_measured_values():
    codes = np.array([[0,0,0,0], [1,0,0,0], [1,1,1,0], [1,1,1,1], [2,1,1,1]])
    known = np.array([[0., 100.], [8., 80.], [9., 60.]])
    output = interpolate_code_responses(codes, [0, 3, 4], known)
    np.testing.assert_array_equal(output[[0,3,4]], known)
    np.testing.assert_allclose(output[1], [2.,95.])
    np.testing.assert_allclose(output[2], [6.,85.])


def test_interpolation_handles_one_state_and_rejects_unmeasured_endpoint():
    a = np.ones((1,4), dtype=np.int32)
    np.testing.assert_array_equal(interpolate_code_responses(a,[0],[[3.]]), [[3.]])
    with pytest.raises(ValueError, match="both endpoints"):
        interpolate_code_responses(np.vstack((a,a*2)), [0], [[3.]])
