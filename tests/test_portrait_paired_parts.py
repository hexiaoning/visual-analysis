import numpy as np
import pytest

from portrait_paired_parts import paired_part_features


def test_paired_part_features_retain_eye_band_and_resolution_compatibility():
    dark = np.full((16,16,3), 145, dtype=np.uint8)
    dark[6:8,4:12] = 35
    lit = dark.copy()
    lit[6:8,4:12] = 225
    small = paired_part_features(np.stack((dark, lit)), "eyes")
    large = paired_part_features(np.repeat(np.repeat(np.stack((dark, lit)), 2, axis=1), 2, axis=2), "eyes")
    assert small.shape == large.shape
    assert np.linalg.norm(small[0] - small[1]) > 1.
    assert np.isfinite(small).all()
    for size in (16, 32):
        a = np.full((2, size, size, 3), 120, dtype=np.uint8)
        b = paired_part_features(a, "lower")
        np.testing.assert_array_equal(b, 0.)
    with pytest.raises(ValueError, match="known facial part"):
        paired_part_features(dark[None], "invalid")
