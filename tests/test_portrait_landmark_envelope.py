import numpy as np

from portrait_landmark_envelope import LANDMARKS, landmark_envelope_targets


def test_layout_inside_the_joint_hull_preserves_its_variation():
    first = np.zeros((98, 2))
    second = np.full((98, 2), (10., 0.))
    draft = np.full((98, 2), (8., 0.))
    center, envelope, distance = landmark_envelope_targets(draft, [first, second])
    assert distance < 1.e-6
    np.testing.assert_array_equal(envelope, draft)
    np.testing.assert_array_equal(center[LANDMARKS, 0], 5.)


def test_layout_outside_the_hull_uses_only_the_shift_beyond_the_margin():
    first = np.zeros((98, 2))
    second = np.full((98, 2), (10., 0.))
    draft = np.full((98, 2), (18., 0.))
    _, envelope, distance = landmark_envelope_targets(draft, [first, second], tolerance=2.)
    assert np.isclose(distance, 8.)
    np.testing.assert_allclose(envelope[LANDMARKS, 0], 12.)
    unchanged = np.setdiff1d(np.arange(len(draft)), LANDMARKS)
    np.testing.assert_array_equal(envelope[unchanged], draft[unchanged])


def test_envelope_preserves_joint_variation_instead_of_crossing_part_extremes():
    first = np.zeros((98, 2))
    second = np.full((98, 2), (10., 0.))
    draft = second.copy()
    draft[60:76] = first[60:76]
    _, envelope, distance = landmark_envelope_targets(draft, [first, second], tolerance=0.)
    np.testing.assert_allclose(envelope[LANDMARKS, 0], 6., atol=1.e-6)
    np.testing.assert_allclose(distance, np.sqrt(24.))
