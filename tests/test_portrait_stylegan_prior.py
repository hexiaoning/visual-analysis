from types import SimpleNamespace

import numpy as np
import pytest

from scripts.portrait_stylegan_prior import synthesis_prefix


def make_network():
    class Block:
        num_torgb = 1

        def __init__(self, convolutions):
            self.num_conv = convolutions

        def __call__(self, feature, image, styles, **options):
            result = ([] if image is None else image) + [styles[0, :, 0].tolist()]
            return options["noise_mode"], result

    return SimpleNamespace(block_resolutions=(4, 8, 16), w_dim=1,
                           b4=Block(1), b8=Block(2), b16=Block(2))


def test_stylegan_prefix_shares_torgb_style_with_next_block():
    styles = np.arange(6).reshape(1, 6, 1)
    feature, rgb = synthesis_prefix(make_network(), styles, 8, noise_mode="const")
    assert feature == "const"
    assert rgb == [[0, 1], [1, 2, 3]]


def test_stylegan_prefix_rejects_missing_style_and_unknown_resolution():
    styles = np.arange(3).reshape(1, 3, 1)
    with pytest.raises(ValueError, match="Not enough styles"):
        synthesis_prefix(make_network(), styles, 16, noise_mode="const")
    with pytest.raises(ValueError, match="not a synthesis block"):
        synthesis_prefix(make_network(), styles, 32, noise_mode="const")
