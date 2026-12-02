from fractions import Fraction

import numpy as np
import pytest

from portrait_contrast_replay import project_common_contrast
from portrait_preimage import BlockMeanCamera


def test_maximal_common_contrast_matches_integer_sweep():
    rng = np.random.default_rng(118)
    camera = BlockMeanCamera(2, Fraction(7, 8))
    draft = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    exact = rng.choice([0, 19, 63, 128, 219, 250, 255], size=draft.shape).astype(np.uint8)
    observed = camera.forward(exact)
    result, contrast = project_common_contrast(camera, observed, draft, exact)
    assert camera.contains(observed, result)
    source = camera.blocks(draft).reshape(-1, 3, 4).astype(np.int64)
    target = camera.blocks(exact).reshape(-1, 3, 4).sum(axis=2)
    controls = np.arange(1025)[:, None, None]
    new = camera.blocks(result).reshape(source.shape)
    for i, q in enumerate(contrast.ravel()):
        centered = 4*source[i] - source[i].sum(axis=1)[:, None]
        grid = controls*centered + 1024*target[i, :, None]
        maximum = np.flatnonzero(((grid >= 0) & (grid <= 255*4096)).all(axis=(1,2)))[-1]
        assert maximum == q
        np.testing.assert_array_equal(target[i], new[i].sum(axis=1))
        assert np.max(np.abs(grid[q]/4096 - new[i])) < 1.
        lower = source[i, :, :, None] < source[i, :, None, :]
        assert not np.any(lower & (new[i, :, :, None] > new[i, :, None, :]))


def test_subtiles_keep_color_sums_and_exact_replay():
    rng = np.random.default_rng(19)
    camera = BlockMeanCamera(4, Fraction(3, 4))
    tile = BlockMeanCamera(2)
    img = rng.integers(0, 256, (12, 8, 3), dtype=np.uint8)
    seed = rng.integers(0, 256, img.shape, dtype=np.uint8)
    obs = camera.forward(seed)
    projected, contrast = project_common_contrast(camera, obs, img, seed, subdivisions=2)
    assert camera.contains(obs, projected)
    np.testing.assert_array_equal(tile.blocks(seed).sum(axis=1), tile.blocks(projected).sum(axis=1))
    assert contrast.shape == (6, 4)
    np.testing.assert_array_equal(project_common_contrast(camera, obs, seed, seed)[0], seed)
    with pytest.raises(ValueError, match="divisor"):
        project_common_contrast(camera, obs, img, seed, subdivisions=3)
