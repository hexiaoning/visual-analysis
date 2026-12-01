from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from portrait_part_composition import apply_part_texture, disjoint_part_masks, part_combinations
from portrait_preimage import BlockMeanCamera


def test_mask_overlap_has_single_owner():
    first = np.zeros((14, 17), np.float32)
    second = np.zeros_like(first)
    first[2:10, 2:10] = 1.
    second[6:13, 6:16] = .7
    result = disjoint_part_masks([first, second], feather=3.)
    assert not np.any((result[0] > 0) & (result[1] > 0))
    assert np.max(result[0]) == 1.
    assert np.max(result[1]) == pytest.approx(.7)
    assert np.count_nonzero(result[:, 0, :]) == 0


def test_entire_product_has_exact_replay_when_parts_share_one_sensor_block():
    random = np.random.default_rng(271)
    anchor = np.full((12, 12, 3), 119, np.uint8)
    camera = BlockMeanCamera(12)
    masks = np.zeros((2, 12, 12), np.float32)
    masks[0, 1:8, 1:6] = 1
    masks[1, 4:11, 6:11] = 1
    choices = []
    for part in masks:
        proposals = random.integers(20, 200, (2, *anchor.shape), np.uint8)
        choices.append([apply_part_texture(camera, anchor, donor, part, sigma=1.2) for donor in proposals])
    complete = list(part_combinations(camera, anchor, choices))
    assert [index for index, _ in complete] == list(product(range(3), repeat=2))
    assert len({image.tobytes() for _, image in complete}) == 9
    for index, image in complete:
        for part, level, family in zip(masks, index, choices, strict=True):
            expected = family[level-1] if level else anchor
            np.testing.assert_array_equal(image[part > 0], expected[part > 0])
        assert camera.contains(camera.forward(anchor), image)


def test_composition_rejects_changed_sensor_sums_and_overlapping_edits():
    camera = BlockMeanCamera(2)
    anchor = np.full((2, 2, 3), 60, np.uint8)
    variant = anchor.copy()
    variant[0, 0] += 2
    with pytest.raises(ValueError, match="block sum"):
        list(part_combinations(camera, anchor, [[variant]]))
    variant[0, 1] -= 2
    with pytest.raises(ValueError, match="disjoint"):
        list(part_combinations(camera, anchor, [[variant], [variant]]))
