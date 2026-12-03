from fractions import Fraction
from itertools import combinations, islice, product
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from portrait_part_composition import (
    _relax_infeasible_core, _search_part_states, add_preimage_edits, apply_layered_texture,
    apply_part_shift, apply_part_texture, balanced_eye_part_choices, balanced_eye_shift_choices, balanced_part_triplets,
    best_ordered_part_choices, blend_preimage_parts, compose_disjoint_preimage_choices,
    compare_semantic_texture,
    deform_preimage_texture, disjoint_part_masks, limit_texture_change, ordered_part_choices, paired_part_choices,
    pair_interaction_order, part_combinations,
    replay_safe_part_edits, replay_safe_part_shifts, semantic_texture_mask, spread_ordered_choices, staged_eye_shift_choices,
    transfer_texture_bands, warp_preimage_edit,
)
from portrait_preimage import BlockMeanCamera
from portrait_thumbnail_registration import warp_local


def test_balanced_part_triplets_cover_each_pair_per_page_and_resume():
    for side in (1, 4, 5):
        grid = list(balanced_part_triplets(side))
        assert sorted(grid) == list(product(range(side), repeat=3))
        for first in range(0, len(grid), side * side):
            page = grid[first:first + side * side]
            for a, b in combinations(range(3), 2):
                assert sorted((row[a], row[b]) for row in page) == list(product(range(side), repeat=2))
        pivot = len(grid) // 2
        assert list(balanced_part_triplets(side, start=pivot)) == grid[pivot:]
        assert not list(balanced_part_triplets(side, start=len(grid)))
    assert [list(balanced_part_triplets(5, start=page * 25))[0][2] for page in range(5)] == [0, 1, 4, 2, 3]
    with pytest.raises(ValueError, match="positive local choice count"):
        list(balanced_part_triplets(True))
    with pytest.raises(ValueError, match="ordinal out of range"):
        list(balanced_part_triplets(5, start=126))


def test_ordered_part_choices_streams_complete_cost_order_with_ties():
    costs = ([.5, -.5, -.5], [3., 0.], [5., -1., 1.])
    expected = list(product(*(range(len(part)) for part in costs)))

    def prices(state):
        return sum(part[i] for part, i in zip(costs, state, strict=True))

    result = list(ordered_part_choices(costs))
    assert sorted(result) == sorted(expected)
    assert [prices(row) for row in result] == sorted(prices(row) for row in expected)
    assert result[0] == (1, 1, 1)
    assert list(ordered_part_choices([[], [0.]])) == []
    assert list(ordered_part_choices([])) == [()]
    with pytest.raises(ValueError, match="finite costs"):
        list(ordered_part_choices([[np.nan]]))


def test_pair_interaction_order_counts_joint_settings_and_retains_every_option():
    states = np.asarray(list(product(range(2), range(2), range(3))))
    costs = np.linspace(0., 1., len(states))
    pairs = tuple(combinations(range(states.shape[1]), 2))
    remaining = list(range(len(states)))
    expected = []
    for _ in range(7):
        chosen = min(remaining, key=lambda i: (costs[i] + .23 * sum(
            all(states[i, axis] == states[j, axis] for axis in pair)
            for j in expected for pair in pairs), i))
        expected.append(chosen)
        remaining.remove(chosen)
    assert pair_interaction_order(states, costs, depth=7, repeat_penalty=.23) == expected + remaining
    assert pair_interaction_order(states, costs, depth=7, repeat_penalty=0.) == list(range(len(states)))
    with pytest.raises(ValueError, match="valid depth"):
        pair_interaction_order(states, costs, depth=len(states)+1, repeat_penalty=.23)


def test_spread_ordered_choices_reaches_rank_extremes_and_completes_each_round():
    assert list(spread_ordered_choices(0)) == []
    assert list(spread_ordered_choices(1)) == [0]
    assert list(islice(spread_ordered_choices(9), 5)) == [0, 8, 4, 2, 6]
    assert list(islice(spread_ordered_choices(70), 5)) == [0, 69, 34, 17, 51]
    for width in range(2, 72):
        assert sorted(spread_ordered_choices(width)) == list(range(width))
    with pytest.raises(ValueError, match="nonnegative"):
        list(spread_ordered_choices(-1))


def test_balanced_eye_part_choices_covers_bilateral_pairs_and_resumes():
    for anchors, donors in ((4, 8), (8, 8), (32, 96)):
        grid = list(balanced_eye_part_choices(anchors, donors))
        assert len(grid) == len(set(grid)) == anchors*donors**2
        for offset in (0, donors, len(grid)-donors):
            sample = np.array(grid[offset:offset+donors])
            np.testing.assert_array_equal(np.bincount(sample[:,0]), np.full(anchors, donors//anchors))
            np.testing.assert_array_equal(np.sort(sample[:,1]), np.arange(donors))
            np.testing.assert_array_equal(np.sort(sample[:,2]), np.arange(donors))
        first_rotation = grid[:donors**2]
        assert len({(left,right) for _,left,right in first_rotation}) == donors**2
        assert len({(anchor,left) for anchor,left,_ in first_rotation}) == anchors*donors
        assert len({(anchor,right) for anchor,_,right in first_rotation}) == anchors*donors
        pivot = donors**2+5
        assert list(islice(balanced_eye_part_choices(anchors, donors, start=pivot), 7)) == grid[pivot:pivot+7]
        assert list(balanced_eye_part_choices(anchors, donors, start=len(grid))) == []
    with pytest.raises(ValueError, match="power-of-two"):
        list(balanced_eye_part_choices(6, 12))
    with pytest.raises(ValueError, match="ordinal"):
        list(balanced_eye_part_choices(4, 8, start=257))


def test_balanced_eye_shifts_cover_each_coordinate_pair_and_resume():
    for side in (5, 7, 11):
        grid = list(balanced_eye_shift_choices(side))
        assert set(grid) == set(product(range(side), repeat=4))
        for offset in (0, side**2, len(grid)-side**2):
            page = grid[offset:offset+side**2]
            for a, b in combinations(range(4), 2):
                assert len({(row[a], row[b]) for row in page}) == side**2
            for start in range(0, len(page), side):
                for axis in zip(*page[start:start+side], strict=True):
                    assert sorted(axis) == list(range(side))
        pivot = side**2-2
        assert list(islice(balanced_eye_shift_choices(side, start=pivot), 7)) == grid[pivot:pivot+7]
        assert list(balanced_eye_shift_choices(side, start=len(grid))) == []
    with pytest.raises(ValueError, match="coprime"):
        list(balanced_eye_shift_choices(9))
    with pytest.raises(ValueError, match="ordinal"):
        list(balanced_eye_shift_choices(11, start=11**4+1))


def test_staged_eye_shifts_exhaust_the_nearby_grid_and_resume_through_skipped_cursors():
    for side, nearby in ((7, 5), (11, 7)):
        grid = list(staged_eye_shift_choices(side, nearby))
        ids = [n for n, _ in grid]
        assert ids == sorted(set(ids))
        assert len(grid) == side**4
        assert {row for _,row in grid} == set(product(range(side), repeat=4))
        assert [row for _,row in grid[:nearby**4]] == list(balanced_eye_shift_choices(nearby))
        for skip in (1, nearby**4-1, nearby**4, nearby**4+1, ids[-1]):
            resumed = list(islice(staged_eye_shift_choices(side, nearby, cursor=skip), 9))
            assert resumed == [(n,row) for n,row in grid if n>=skip][:9]
        assert list(staged_eye_shift_choices(side, nearby, cursor=nearby**4+side**4)) == []
    with pytest.raises(ValueError, match="nested"):
        list(staged_eye_shift_choices(7, 7))
    with pytest.raises(ValueError, match="cursor"):
        list(staged_eye_shift_choices(7, 5, cursor=-1))


def test_best_ordered_part_choices_merges_policies_without_dropping_or_repeating():
    policies = (([0., 4., 2.], [3., 0.]), ([2., 0., 4.], [0., 3.]), ([0., 4., 2.], [3., 0.]))

    def minimum(choice):
        return min(sum(part[i] for part, i in zip(policy, choice, strict=True)) for policy in policies)

    expected = list(product(range(3), range(2)))
    measured = list(best_ordered_part_choices(policies))
    assert sorted(measured) == expected
    assert [minimum(choice) for choice in measured] == sorted(minimum(choice) for choice in expected)
    assert measured[:2] == [(0, 1), (1, 0)]
    with pytest.raises(ValueError, match="matching finite cost vectors"):
        list(best_ordered_part_choices([[[1., 2.]], [[1.]]]))


def test_add_preimage_edits_combines_overlaps_and_repairs_saturation():
    camera = BlockMeanCamera(4, Fraction(3, 4))
    anchor = np.full((8, 8, 3), 100, np.uint8)
    baseline = camera.blocks(anchor).sum(axis=1)
    active = np.zeros(anchor.shape[:2], dtype=bool)
    active[0, :3] = True
    for change in (40, 80):
        first = anchor.copy()
        second = anchor.copy()
        first[0, 0] += change
        first[0, 1] -= change
        second[0, 0] += change
        second[0, 2] -= change
        result = add_preimage_edits(camera, anchor, (first, second))
        np.testing.assert_array_equal(camera.blocks(result).sum(axis=1), baseline)
        np.testing.assert_array_equal(camera.forward(result), camera.forward(anchor))
        np.testing.assert_array_equal(result[~active], anchor[~active])
        if change == 40:
            np.testing.assert_array_equal(result[0, :3, 0], [180, 60, 60])
        else:
            assert np.any(result[0, :3] != anchor[0, :3])
    first[0, 0, 0] += 1
    with pytest.raises(ValueError, match="integer block sums"):
        add_preimage_edits(camera, anchor, (first,))


def test_add_preimage_edits_checks_integer_sums_in_each_changed_block():
    camera = BlockMeanCamera(8, Fraction(3, 4))
    anchor = np.full((48, 64, 3), 120, np.uint8)
    edit = anchor.copy()
    edit[23, 24, 1] += 5
    edit[23, 32, 1] -= 5
    with pytest.raises(ValueError, match="integer block sums"):
        add_preimage_edits(camera, anchor, (edit,))
    edit[22, 25, 1] -= 5
    edit[22, 33, 1] += 5
    np.testing.assert_array_equal(add_preimage_edits(camera, anchor, (anchor, edit)), edit)
    np.testing.assert_array_equal(add_preimage_edits(camera, anchor, ()), anchor)


def test_disjoint_preimage_choices_reuse_exact_edits_even_in_shared_blocks():
    camera = BlockMeanCamera(4)
    anchor = np.full((8, 12, 3), 120, np.uint8)
    masks = np.zeros((2, 8, 12), dtype=bool)
    masks[0, :2, :2] = True
    masks[1, 2:4, :2] = True
    edits = []
    for y in (0, 2):
        image = anchor.copy()
        image[y, 0] += 90
        image[y, 1] -= 90
        edits.append(image)
    families = [(anchor, edits[0]), (anchor, edits[1])]
    choices = list(product(range(2), repeat=2))
    actual = list(compose_disjoint_preimage_choices(camera, anchor, masks, families, choices))
    for photo, (left, right) in zip(actual, choices, strict=True):
        expected = add_preimage_edits(camera, anchor, (families[0][left], families[1][right]))
        np.testing.assert_array_equal(photo, expected)
        np.testing.assert_array_equal(camera.forward(photo), camera.forward(anchor))
    with pytest.raises(ValueError, match="out of range"):
        list(compose_disjoint_preimage_choices(camera, anchor, masks, families, [(-1, 0)]))
    with pytest.raises(ValueError, match="confined"):
        list(compose_disjoint_preimage_choices(camera, anchor, masks[::-1], families, choices))
    edits[0][0, 0] -= 1
    with pytest.raises(ValueError, match="integer block sums"):
        list(compose_disjoint_preimage_choices(camera, anchor, masks, families, choices))


def test_warp_preimage_edit_moves_only_the_signed_detail():
    camera = BlockMeanCamera(4, Fraction(3, 4))
    anchor = np.broadcast_to((90 + np.arange(8, dtype=np.uint8))[None, :, None], (8, 8, 3)).copy()
    support = np.zeros((8, 8), dtype=bool)
    support[1:3, :4] = True
    edited = anchor.copy()
    edited[1, 1] += 40
    edited[1, 2] -= 40
    identity = [[1, 0, 0], [0, 1, 0]]
    np.testing.assert_array_equal(warp_preimage_edit(camera, anchor, edited, identity, support), edited)
    shifted = [[1, 0, 1], [0, 1, 1]]
    result = warp_preimage_edit(camera, anchor, edited, shifted, support)
    expected = anchor.copy()
    expected[2, 2] += 40
    expected[2, 3] -= 40
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(camera.forward(result), camera.forward(anchor))
    with pytest.raises(ValueError, match="invertible affine"):
        warp_preimage_edit(camera, anchor, edited, [[1, 0, 0], [0, 0, 0]], support)


def test_warp_preimage_translation_matches_full_frame_with_edge_and_interior_support():
    camera = BlockMeanCamera(8, Fraction(3, 4))
    rng = np.random.default_rng(28)
    anchor = rng.integers(0, 256, size=(64, 80, 3), dtype=np.uint8)
    edited = rng.integers(0, 256, size=anchor.shape, dtype=np.uint8)
    for y, x in ((0, 0), (47, 65), (20, 35)):
        support = np.zeros(anchor.shape[:2], dtype=bool)
        support[y:y+17, x:x+15] = True
        support[y+3:y+7, x+4:x+8] = False
        delta = edited.astype(np.float32) - anchor
        delta[~support] = 0.
        for dx, dy in ((0., 0.), (1.5, -.6), (-.75, 2.25), (22.8, -25.4)):
            transform = np.array([[1., 0., dx], [0., 1., dy]], dtype=np.float32)
            shifted = cv2.warpAffine(delta, transform, anchor.shape[1::-1])
            shifted[~support] = 0.
            draft = np.clip(np.rint(anchor + shifted), 0, 255).astype(np.uint8)
            expected = camera.project_matching_sums(draft, anchor, preserve=~support)
            actual = warp_preimage_edit(camera, anchor, edited, transform, support)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(camera.forward(actual), camera.forward(anchor))


def test_warp_preimage_edit_splits_coarse_and_fine_motion():
    camera = BlockMeanCamera(4, Fraction(3, 4))
    anchor = np.full((12, 12, 3), 110, dtype=np.uint8)
    edited = anchor.copy()
    edited[5, 5] += 60
    edited[5, 6] -= 60
    support = np.zeros(anchor.shape[:2], dtype=bool)
    support[3:9, 3:9] = True
    right = [[1, 0, 1], [0, 1, 0]]
    down = [[1, 0, 0], [0, 1, 1]]
    coherent = warp_preimage_edit(camera, anchor, edited, right, support)
    separated = warp_preimage_edit(camera, anchor, edited, right, support, detail_matrix=down, detail_scale=1.)
    np.testing.assert_array_equal(warp_preimage_edit(camera, anchor, edited, right, support,
                                                    detail_matrix=right, detail_scale=1.), coherent)
    assert not np.array_equal(separated, coherent)
    assert separated[6, 5, 0] > coherent[6, 5, 0]
    np.testing.assert_array_equal(separated[~support], anchor[~support])
    np.testing.assert_array_equal(camera.blocks(separated).sum(axis=1), camera.blocks(anchor).sum(axis=1))
    with pytest.raises(ValueError, match="detail scale"):
        warp_preimage_edit(camera, anchor, edited, right, support, detail_matrix=down, detail_scale=0.)


def test_deform_preimage_texture_keeps_sensor_totals_and_locked_pixels():
    camera = BlockMeanCamera(4, Fraction(3, 4))
    photo = np.full((12, 12, 3), 120, dtype=np.uint8)
    photo[4:7, 4:7] = 190
    locked = np.ones((12, 12), dtype=bool)
    locked[3:9, 3:9] = False
    zero = np.zeros((12, 12, 2), dtype=np.float32)
    geometry, detail = zero.copy(), zero.copy()
    geometry[~locked] = (-1., 0.)
    detail[~locked] = (0., -1.)
    np.testing.assert_array_equal(deform_preimage_texture(camera, photo, zero, preserve=locked), photo)
    coherent = deform_preimage_texture(camera, photo, geometry, preserve=locked)
    split = deform_preimage_texture(camera, photo, geometry, preserve=locked, detail=detail, detail_scale=1.)
    np.testing.assert_array_equal(deform_preimage_texture(camera, photo, geometry, preserve=locked,
                                                         detail=geometry), coherent)
    assert not np.array_equal(coherent, split)
    for altered in (coherent, split):
        np.testing.assert_array_equal(altered[locked], photo[locked])
        np.testing.assert_array_equal(camera.blocks(altered).sum(axis=1), camera.blocks(photo).sum(axis=1))


def test_blended_preimages_share_one_sensor_bin_and_keep_the_exterior():
    camera = BlockMeanCamera(4, Fraction(1))
    anchor = np.full((8, 8, 3), 100, np.uint8)
    observation = camera.forward(anchor)
    _, ceiling = camera.bounds(observation)
    slack = ceiling[0, 0, 0] - 1600
    masks = np.zeros((2, 8, 8), np.float32)
    masks[0, :4, :2] = .6
    masks[1, :4, 2:4] = .6
    masks[0, 1, 1] = masks[1, 1, 2] = 1.
    donors = (anchor.copy(), anchor.copy())
    donors[0][1, 1] += int(slack)
    donors[1][1, 2] += int(slack)
    source_families = tuple((image,) for image in donors)
    total = camera.blocks(anchor).sum(axis=1)
    for use_slack in (False, True):
        families = blend_preimage_parts(camera, observation, anchor, masks, source_families,
                                        use_quantizer_slack=use_slack)
        states = dict(part_combinations(camera, anchor, families, observation=observation))
        assert len(states) == 4
        for candidate in states.values():
            np.testing.assert_array_equal(camera.forward(candidate), observation)
            np.testing.assert_array_equal(candidate[~masks.any(axis=0)], anchor[~masks.any(axis=0)])
        combined = states[1, 1]
        assert not np.array_equal(combined, anchor)
        assert (not np.array_equal(camera.blocks(combined).sum(axis=1), total)) == use_slack
        np.testing.assert_array_equal(combined[1, 1:3], (donors[0][1, 1], donors[1][1, 2]))
    wrong = anchor.copy()
    wrong[:4, :4] += 3
    with pytest.raises(ValueError, match='source must reproduce'):
        blend_preimage_parts(camera, observation, anchor, masks, ((wrong,), (donors[1],)))


def test_layered_texture_keeps_shared_block_sums_and_the_unedited_exterior():
    camera = BlockMeanCamera(4, Fraction(3, 2), -17)
    random = np.random.default_rng(799)
    anchor = np.full((12, 16, 3), 103, np.uint8)
    donors = random.integers(0, 255, (2, *anchor.shape), np.uint8)
    a = np.zeros(anchor.shape[:2], np.float32)
    b = np.zeros_like(a)
    a[1:9, 1:8] = .5
    b[3:10, 5:14] = .5
    output = apply_layered_texture(camera, anchor, zip(donors, (a, b), strict=True), sigma=1.5)
    np.testing.assert_array_equal(camera.blocks(output).sum(axis=1), camera.blocks(anchor).sum(axis=1))
    np.testing.assert_array_equal(output[a + b == 0], anchor[a + b == 0])
    assert np.any(output[a > 0] != anchor[a > 0])
    assert np.any(output[b > 0] != anchor[b > 0])
    for cap in (0, 4, 255):
        limited = apply_layered_texture(camera, anchor, zip(donors, (a, b), strict=True),
                                        sigma=1.5, maximum_change=cap)
        assert np.max(np.abs(limited.astype(np.int16) - anchor)) <= cap
        np.testing.assert_array_equal(camera.blocks(limited).sum(axis=1), camera.blocks(anchor).sum(axis=1))
        np.testing.assert_array_equal(limited[a + b == 0], anchor[a + b == 0])
        if cap == 255:
            np.testing.assert_array_equal(limited, output)
    with pytest.raises(ValueError, match="sum to at most one"):
        apply_layered_texture(camera, anchor, ((donors[0], a * 2), (donors[1], b)), sigma=1.5)
    with pytest.raises(ValueError, match="identical block sums"):
        limit_texture_change(camera, anchor, anchor + 1, 4)


def test_layered_texture_identical_half_layers_match_one_full_layer():
    camera = BlockMeanCamera(3)
    anchor = np.full((9, 9, 3), 85, np.uint8)
    donor = np.random.default_rng(43).integers(4, 225, anchor.shape, dtype=np.uint8)
    weight = np.zeros(anchor.shape[:2], np.float32)
    weight[1:8, 1:8] = 1
    single = apply_part_texture(camera, anchor, donor, weight, sigma=2.)
    layers = ((donor, weight * .5), (donor, weight * .5))
    np.testing.assert_array_equal(apply_layered_texture(camera, anchor, layers, sigma=2.), single)


def test_band_transfer_distinguishes_reversed_contrast_from_equal_energy():
    camera = BlockMeanCamera(8, Fraction(7, 8))
    y, x = np.indices((32, 48))
    source = np.where((x + y) % 2, 88, 168).astype(np.uint8)
    anchor = np.repeat(source[..., None], 3, axis=2)
    reverse = (256 - anchor.astype(np.int16)).astype(np.uint8)
    mask = np.ones(anchor.shape[:2], np.float32)
    outputs = transfer_texture_bands(camera, anchor, reverse, mask)
    np.testing.assert_array_equal(outputs["amplitude"], anchor)
    np.testing.assert_array_equal(outputs["equal-signed"], anchor)
    assert np.abs(outputs["signed"].astype(np.int16) - anchor).max() > 30


@pytest.mark.parametrize("smooth", [False, True])
def test_band_transfer_preserves_the_anchor_sums_and_protected_pixels(smooth):
    camera = BlockMeanCamera(4, Fraction(3, 2), -11)
    rng = np.random.default_rng(126)
    anchor = rng.integers(55, 193, (24, 32, 3), np.uint8)
    donor = rng.integers(24, 227, anchor.shape, np.uint8)
    mask = np.zeros(anchor.shape[:2], np.float32)
    mask[4:20, 3:28] = .8
    outputs = transfer_texture_bands(camera, anchor, donor, mask, smooth=smooth)
    for image in outputs.values():
        np.testing.assert_array_equal(image[mask == 0], anchor[mask == 0])
        np.testing.assert_array_equal(camera.blocks(image).sum(axis=1), camera.blocks(anchor).sum(axis=1))
        assert np.any(image != anchor)
    signed = transfer_texture_bands(camera, anchor, donor, mask, include_amplitude=False, smooth=smooth)
    assert list(signed) == ["signed"]
    np.testing.assert_array_equal(signed["signed"], outputs["signed"])


def test_semantic_feather_only_changes_matching_class_interiors():
    labels = np.ones((24, 32), np.uint8)
    labels[:, 16:] = 2
    labels[:3] = 0
    donor = labels.copy()
    donor[10:14, 7:23] = 3
    result = semantic_texture_mask(labels, donor, np.ones_like(labels, dtype=np.float32))
    assert (result[(labels != donor) | (labels == 0)] == 0).all()
    assert 0. < result[9, 12] < result[6, 10]
    assert 0. < result[18, 15] < result[18, 11]


def test_semantic_texture_keeps_exact_sums_and_protects_mismatched_classes():
    camera = BlockMeanCamera(8, Fraction(7, 8), 5)
    anchor = np.full((32, 48, 3), 124, np.uint8)
    y, x = np.indices(anchor.shape[:2])
    donor = np.repeat(np.where((x + y) % 2, 95, 153).astype(np.uint8)[..., None], 3, axis=2)
    area = np.ones(x.shape, np.float32)
    base_labels = np.ones(x.shape, np.uint8)
    donor_labels = np.where(x < 24, 1, 2).astype(np.uint8)
    results = compare_semantic_texture(camera, anchor, base_labels, [(donor, donor_labels, area)])
    np.testing.assert_array_equal(results["semantic"][:, 24:], anchor[:, 24:])
    assert np.any(results["semantic"][:, :24] != anchor[:, :24])
    assert np.any(results["control"][:, 24:] != anchor[:, 24:])
    sums = camera.blocks(anchor).sum(axis=1)
    for mode, image in results.items():
        np.testing.assert_array_equal(camera.blocks(image).sum(axis=1), sums)
        single = compare_semantic_texture(camera, anchor, base_labels, [(donor, donor_labels, area)], mode=mode)
        assert set(single) == {mode}
        np.testing.assert_array_equal(single[mode], image)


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


def test_part_displacement_preserves_sensor_sums_and_support():
    camera = BlockMeanCamera(4)
    anchor = np.random.default_rng(209).integers(40, 210, (24, 32, 3), dtype=np.uint8)
    mask = np.zeros(anchor.shape[:2], np.float32)
    mask[5:17, 7:21] = .42
    mask[9:13, 11:17] = .8
    shift = [1.5, -.75]
    moved, protected = apply_part_shift(camera, anchor, mask, shift)
    assert protected
    np.testing.assert_array_equal(moved[mask == 0], anchor[mask == 0])
    warped = warp_local(anchor, mask[None], [shift])
    np.testing.assert_array_equal(moved[mask >= .65], warped[mask >= .65])
    np.testing.assert_array_equal(camera.blocks(moved).sum(axis=1), camera.blocks(anchor).sum(axis=1))
    assert not np.array_equal(moved, anchor)


def test_paired_design_covers_every_pair_with_no_repeated_full_state():
    states = paired_part_choices()
    assert len(set(states)) == 9
    for left, right in combinations(range(4), 2):
        assert {(state[left], state[right]) for state in states} == set(product(range(3), repeat=2))

    camera = BlockMeanCamera(2)
    anchor = np.full((2, 2, 3), 100, dtype=np.uint8)
    with pytest.raises(ValueError, match='select one valid level'):
        list(part_combinations(camera, anchor, [()], choices=[(1,)]))


def test_core_protection_relaxes_only_a_block_with_insufficient_capacity():
    camera = BlockMeanCamera(2)
    anchor = np.full((2, 4, 3), 100, np.uint8)
    anchor[:, :2] = 0
    proposal = anchor.copy()
    proposal[0, 0] = (30, 40, 50)
    proposal[0, 2] = (111, 112, 113)
    core = np.zeros((2, 4), bool)
    core[0, ::2] = True
    fixed_outside = np.zeros_like(core)
    fixed_outside[1, 0] = True
    kept = _relax_infeasible_core(camera, proposal, anchor, fixed_outside, core)
    assert np.count_nonzero(kept) == 1 and kept[0, 2]
    repaired = camera.project_matching_sums(proposal, anchor, preserve=kept | fixed_outside)
    np.testing.assert_array_equal(repaired[kept], proposal[kept])
    np.testing.assert_array_equal(camera.blocks(repaired).sum(axis=1), camera.blocks(anchor).sum(axis=1))


def test_combination_checks_shared_bin_room_across_all_independent_choices():
    camera = BlockMeanCamera(2, Fraction(1, 4))
    anchor = np.full((2, 2, 3), 100, dtype=np.uint8)
    observation = camera.forward(anchor)
    left, right = anchor.copy(), anchor.copy()
    left[0, 0] += 5
    right[0, 1] += 5
    assert camera.contains(observation, left) and camera.contains(observation, right)
    with pytest.raises(ValueError, match='when combined'):
        list(part_combinations(camera, anchor, [(left,), (right,)], observation=observation, choices=[(0, 0)]))
    right[0, 1] -= 3
    variants = list(part_combinations(camera, anchor, [(left,), (right,)], observation=observation))
    assert len(variants) == 4 and all(camera.contains(observation, image) for _, image in variants)
    assert not np.array_equal(camera.blocks(variants[-1][1]).sum(axis=1), camera.blocks(anchor).sum(axis=1))


def test_filter_keeps_individually_invalid_edits_that_cancel():
    camera = BlockMeanCamera(2)
    anchor = np.full((2, 2, 3), 100, np.uint8)
    raw = camera.forward(anchor)
    first, second = anchor.copy(), anchor.copy()
    first[0, 0] += 18
    second[1, 1] -= 18
    assert not camera.contains(raw, first)
    assert not camera.contains(raw, second)
    states = list(part_combinations(camera, anchor, [(first,), (second,)],
                                    observation=raw, compatible_only=True))
    assert [levels for levels, _ in states] == [(0, 0), (1, 1)]
    assert all(camera.contains(raw, raster) for _, raster in states)
    assert tuple(states[-1][1][0, 0]) == (118, 118, 118)
    assert tuple(states[-1][1][1, 1]) == (82, 82, 82)
    states = list(part_combinations(camera, anchor, [(first,), (second,)],
                                    observation=raw, compatible_only=True,
                                    choices=[(1, 1), (0, 1), (0, 0)]))
    assert [levels for levels, _ in states] == [(1, 1), (0, 0)]


def test_part_search_matches_forward_replay_exhaustively():
    rng = np.random.default_rng(80143)
    for gain in (Fraction(0), Fraction(2, 3), Fraction(-1), Fraction(3, 2)):
        camera = BlockMeanCamera(2, gain)
        for _ in range(8):
            anchor = rng.integers(0, 256, (4, 4, 3), dtype=np.uint8)
            raw = camera.forward(anchor)
            families = []
            for row in range(4):
                choices = []
                for _ in range(2):
                    option = anchor.copy()
                    option[row] = rng.integers(0, 256, (4, 3), dtype=np.uint8)
                    choices.append(option)
                families.append(choices)
            expected = {}
            for levels in product(range(3), repeat=4):
                merged = anchor.copy()
                for row, level in enumerate(levels):
                    if level:
                        merged[row] = families[row][level-1][row]
                if camera.contains(raw, merged):
                    expected[levels] = merged.tobytes()
            result = part_combinations(camera, anchor, families, observation=raw, compatible_only=True)
            actual = [(levels, raster.tobytes()) for levels, raster in result]
            assert actual == list(expected.items())


def test_filtered_composition_needs_an_observation_and_can_be_empty():
    camera = BlockMeanCamera(2)
    anchor = np.full((2, 2, 3), 100, np.uint8)
    with pytest.raises(ValueError, match='requires an observation'):
        list(part_combinations(camera, anchor, [], compatible_only=True))
    assert list(part_combinations(camera, anchor, [], observation=camera.forward(anchor + 1),
                                  compatible_only=True)) == []


def test_large_part_product_keeps_compensating_paths():
    positive = np.array([[0], [2]], np.int64)
    negative = -positive
    deltas = [positive] * 7 + [negative] * 6
    bounds = np.zeros(1, np.int64)
    expected = [state for state in product(range(2), repeat=13) if sum(state[:7]) == sum(state[7:])]
    assert list(_search_part_states(deltas, bounds, bounds)) == expected


def test_part_shifts_can_use_real_bin_slack_without_breaking_compatible_products():
    camera = BlockMeanCamera(8, Fraction(5, 3))
    rng = np.random.default_rng(552)
    anchor = rng.integers(155, 243, (24, 32, 3), dtype=np.uint8)
    masks = np.zeros((2, 24, 32), dtype=np.float32)
    masks[0, 4:14, 5:13] = .8
    masks[1, 11:22, 13:24] = .75
    observation = camera.forward(anchor)
    families, down, up = replay_safe_part_shifts(camera, observation, anchor, masks,
                                                  [[[1.5, -.75], [-1., 1.]], [[-.5, 2.], [0., -1.]]])
    lower, upper = camera.bounds(observation)
    baseline = camera.blocks(anchor).sum(axis=1).reshape(observation.shape)
    assert np.all(down.sum(axis=0) <= baseline-lower)
    assert np.all(up.sum(axis=0) <= upper-baseline)
    assert down.sum()+up.sum()>0
    for family, mask in zip(families,masks,strict=True):
        for image in family:
            np.testing.assert_array_equal(image[mask == 0], anchor[mask == 0])
    outputs = list(part_combinations(camera, anchor, families, observation=observation))
    assert len(outputs)==9
    assert all(camera.contains(observation, image) for _, image in outputs)
    assert any(not np.array_equal(camera.blocks(image).sum(axis=1).reshape(observation.shape), baseline)
               for _, image in outputs)


def test_sum_interval_projection_respects_bounds_and_fixed_values():
    camera = BlockMeanCamera(2)
    source = np.full((2, 2, 3), 80, np.uint8)
    source[0, 0] = 100
    lower = np.full((1, 1, 3), 285, np.int64)
    upper = np.full_like(lower, 310)
    fixed = np.array([[True, False], [False, False]])
    projected = camera.project_sum_intervals(source, lower, upper, preserve=fixed)
    np.testing.assert_array_equal(projected[fixed], source[fixed])
    np.testing.assert_array_equal(camera.blocks(projected).sum(axis=1), upper.ravel())
    with pytest.raises(ValueError, match='feasible integer sum'):
        camera.project_sum_intervals(source, lower, np.full_like(lower, 1021))


def test_arbitrary_part_edits_are_composable_and_confined_to_their_masks():
    camera = BlockMeanCamera(4, Fraction(3, 2))
    anchor = np.full((8, 8, 3), 212, np.uint8)
    raw = camera.forward(anchor)
    masks = np.zeros((2, 8, 8), np.float32)
    masks[0, 1:4, 1:3] = 1.
    masks[1, 1:4, 3:6] = .7
    moved = [anchor.copy(), anchor.copy()]
    moved[0][masks[0] > 0] = (123, 239, 99)
    moved[1][masks[1] > 0] = (232, 73, 219)
    families,_,_ = replay_safe_part_edits(camera, raw, anchor, masks, [(moved[0],), (moved[1],)])
    frames = list(part_combinations(camera, anchor, families, observation=raw))
    assert len(frames)==4 and all(camera.contains(raw, img) for _, img in frames)
    assert not np.array_equal(frames[-1][1], anchor)
    fixed, _, _ = replay_safe_part_edits(camera, raw, anchor, masks, [(moved[0],), (moved[1],)],
                                        smooth=True, use_quantizer_slack=False)
    equal_sums = list(part_combinations(camera, anchor, fixed))
    assert len(equal_sums) == 4 and all(camera.contains(raw, img) for _, img in equal_sums)
    np.testing.assert_array_equal(camera.blocks(equal_sums[-1][1]).sum(axis=1), camera.blocks(anchor).sum(axis=1))
    with pytest.raises(ValueError, match='confined to its part'):
        replay_safe_part_edits(camera, raw, anchor, masks, [(moved[1],), (moved[0],)])
