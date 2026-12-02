from fractions import Fraction

import numpy as np

from portrait_joint_transport import regional_transport, transported_sources
from portrait_preimage import BlockMeanCamera


def test_feathered_transport_preserves_pure_pixels_and_avoids_a_double_edge():
    anchor = np.full((32, 64, 3), 30, np.uint8)
    alternate = anchor.copy()
    anchor[:, 24:] = 240
    alternate[:, 30:] = 240
    row = np.interp(np.arange(64), [0, 8, 18, 40, 55, 63], [0., 0., .5, .5, 1., 1.])
    mask = np.broadcast_to(row, anchor.shape[:2]).astype(np.float32)
    flow = np.zeros((*mask.shape, 2), np.float32)
    flow[..., 0] = 6.

    first, second, scale = transported_sources(anchor, alternate, mask, flow)
    assert scale == 1.
    np.testing.assert_array_equal(first[mask == 0.], anchor[mask == 0.])
    np.testing.assert_array_equal(second[mask == 1.], alternate[mask == 1.])
    np.testing.assert_array_equal(first[:, 18:40], second[:, 18:40])
    assert set(np.unique(first[:, 18:40, 0])) == {30, 240}
    first, second, _ = transported_sources(anchor, alternate, mask, np.zeros_like(flow))
    np.testing.assert_array_equal(first, anchor)
    np.testing.assert_array_equal(second, alternate)


def test_joint_transport_makes_distinct_replayable_variants_inside_the_support():
    rng = np.random.default_rng(37)
    anchor = rng.integers(35, 220, (96, 96, 3), dtype=np.uint8)
    alternate = np.roll(anchor, (3, 2), axis=(0, 1))
    marks = rng.uniform([18, 20], [78, 76], (98, 2))
    marks[60:68] = rng.uniform([27, 34], [34, 38], (8, 2))
    marks[68:76] = rng.uniform([60, 34], [65, 38], (8, 2))
    marks[16] = (48., 77.)
    shifted = marks + (2., 3.)
    camera = BlockMeanCamera(8, Fraction(7, 8))
    observation = camera.forward(anchor)
    make, outside = regional_transport(camera, observation, anchor, alternate, marks, shifted, "both")
    np.testing.assert_array_equal(make(0., texture=0.)[0], anchor)
    pictures = [make(a)[0] for a in (-.45, 0., .65, 1.45)]
    for picture in pictures:
        assert camera.contains(observation, picture)
        np.testing.assert_array_equal(picture[outside], anchor[outside])
    assert len({p.tobytes() for p in pictures}) == 4
