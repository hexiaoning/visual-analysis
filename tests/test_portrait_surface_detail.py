import numpy as np

from portrait_neutral_preimage import symmetric_neutral_offset
from portrait_preimage import BlockMeanCamera
from portrait_surface_detail import surface_detail_renderer


def test_neutral_offset_respects_symmetric_color_headroom_and_fixed_pixels():
    camera = BlockMeanCamera(2)
    image = np.array([[[0, 80, 100], [250, 251, 255]],
                      [[85, 95, 105], [90, 100, 110]]], dtype=np.uint8)
    weight = np.ones((2, 2))
    draft = np.array([[0, 0], [36, -36]])
    offset = symmetric_neutral_offset(camera, image, draft, weight, limit=18)
    np.testing.assert_array_equal(offset, [[0, 0], [18, -18]])
    weight[1, 1] = 0
    assert not symmetric_neutral_offset(camera, image, draft, weight, limit=18).any()


def test_surface_contrasts_compose_without_touching_lips_or_the_camera_sums():
    size = 128
    points = np.full((98, 2), (64., 61.))
    angle = np.linspace(np.pi, 0., 33)
    points[:33] = np.column_stack((64. + 48. * np.cos(angle), 42. + 67. * np.sin(angle)))
    points[60:68] = (43., 39.)
    points[68:76] = (85., 39.)
    angle = np.linspace(np.pi, 3 * np.pi, 12, endpoint=False)
    points[76:88] = np.column_stack((64. + 18. * np.cos(angle), 75. + 5. * np.sin(angle)))
    grid = np.indices((size, size))
    shade = np.where((grid[1] + 2 * grid[0]) % 9 < 3, 92, 160)
    image = (shade[..., None] + np.array([0, 8, 22])).astype(np.uint8)
    camera = BlockMeanCamera(8)
    render, masks = surface_detail_renderer(camera, image, points)
    np.testing.assert_array_equal(render((0, 0, 0)), image)
    np.testing.assert_array_equal(masks[:, 75, 64], 0.)
    assert np.count_nonzero(masks, axis=0).max() == 1
    positive = render((1, 1, 1)).astype(np.int16) - image
    negative = render((-1, -1, -1)).astype(np.int16) - image
    np.testing.assert_array_equal(positive, -negative)
    np.testing.assert_array_equal(positive[..., 0], positive[..., 2])
    np.testing.assert_array_equal(positive[masks.sum(axis=0) == 0.], 0)
    assert all(np.any(positive[mask > 0.]) for mask in masks)
    after = camera.blocks(render((1, -1, 0))).sum(axis=1)
    np.testing.assert_array_equal(after, camera.blocks(image).sum(axis=1))

    smooth, _ = surface_detail_renderer(camera, image, points, smoothing=12)
    after_smoothing = smooth((1, -1, 0))
    np.testing.assert_array_equal(camera.blocks(after_smoothing).sum(axis=1), after)
    np.testing.assert_array_equal(after_smoothing[masks.sum(axis=0) == 0.],
                                  image[masks.sum(axis=0) == 0.])
