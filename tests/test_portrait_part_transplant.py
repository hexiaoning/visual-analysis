from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from portrait_part_transplant import feathered_part_transfer, part_similarity


def test_part_similarity_recovers_uniform_scale_and_translation():
    points = np.array([[10, 3], [14, 8], [3, 1], [15, 1]], np.float64)
    angle = np.deg2rad(15)
    twist = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    destination = points @ twist.T * 1.2 + [7, 19]
    result = part_similarity(points, destination)
    np.testing.assert_allclose(points @ result[:, :2].T + result[:, 2], destination, atol=1.e-10)


def test_blending_matches_boundary_color_and_preserves_a_donor_detail():
    anchor = np.full((44, 52, 3), 128, dtype=np.uint8)
    donor = np.full_like(anchor, 170)
    donor[20:24, 24:28] = 70
    yy, xx = np.mgrid[:44, :52]
    mask = np.clip((17.-np.hypot(yy-22, xx-26))/7., 0., 1.).astype(np.float32)
    identity = np.array([[1., 0., 0.], [0., 1., 0.]])
    for support in (mask, mask > 0):
        blended = feathered_part_transfer(anchor, donor, support, identity, sigma=4.)
        np.testing.assert_array_equal(blended[support == 0], anchor[support == 0])
        assert int(blended[22, 26].max())<60
        assert np.max(np.abs(blended[22, 37].astype(np.int16)-128)) <= 2
