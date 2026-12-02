import numpy as np

from portrait_restoration_frames import eye_aligned_frame
from portrait_thumbnail_registration import similarity_affine


def test_measured_eye_centers_recover_the_known_frame():
    eyes = np.array([[171., 187.], [333., 193.]])
    expected = (.24, -.17, 3.5, 1.06)
    motion = similarity_affine(512, expected)
    target = eyes @ motion[:, :2].T + motion[:, 2]
    assert np.allclose(eye_aligned_frame(eyes, target), expected, atol=1.e-9)


def test_measured_frame_limits_extreme_layout_changes():
    eyes = [[170., 200.], [330., 200.]]
    desired = [[430., 400.], [450., 600.]]
    x, y, angle, scale = eye_aligned_frame(eyes, desired, max_shift=12., max_angle=4.,
                                          scale_bounds=(.9, 1.12))
    assert np.isclose(np.hypot(x, y) * 32., 12.)
    assert angle == -4. and scale == 1.12
