from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from portrait_thumbnail_registration import (
    coarse_gallery_registration,
    local_translation,
    local_translation_hypotheses,
    photometric_duplicate_scores,
    portrait_observation_descriptors,
    refine_similarity,
    shape_descriptors,
    similarity_affine,
    warp_local,
    warp_thumbnails,
)


def _pattern():
    y, x = np.mgrid[:16, :16].astype(np.float32)
    return (28 + 140*np.exp(-((x-5)**2+(y-6)**2)/8)
            + 90*np.exp(-((x-10)**2+(y-10)**2)/4) + 2*y)


def test_similarity_uses_same_pixel_center_in_both_raster_sizes():
    transform = (1.25, -1., 8., 1.12)
    low = similarity_affine(16, transform)
    full = similarity_affine(512, transform)
    sample = np.array([6., 10.])
    full_sample = (sample+.5)*32-.5
    np.testing.assert_allclose((full[:, :2]@full_sample+full[:, 2]+.5)/32-.5,
                               low[:, :2]@sample+low[:, 2])


def test_thumbnail_registration_recovers_shift_despite_tone_change():
    target = _pattern()
    bank = np.stack((target[:, ::-1], target, target[::-1]))
    transform = (1.5, -1.5, 0., 1.)
    observed = warp_thumbnails(bank[1:2], transform)[0]*.63 + 23
    weights = np.ones_like(target)
    result, registration = coarse_gallery_registration(observed, bank, weights)
    assert np.argmax(result) == 1
    np.testing.assert_allclose(registration[1], transform)
    moved, score = refine_similarity(observed, target, weights, registration[1])
    assert score >= result[1] - 1e-6
    assert abs(moved[0]-transform[0]) < .4 and abs(moved[1]-transform[1]) < .4


def test_warp_near_opencv_and_flat_descriptor_is_finite():
    source = _pattern()
    affine = (1.1, -1.4, 8.2, .94)
    output = warp_thumbnails(source[None], affine)[0]
    direct = cv2.warpAffine(source, similarity_affine(16, affine), (16, 16),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    np.testing.assert_allclose(output, direct, atol=3.)
    np.testing.assert_array_equal(shape_descriptors(np.zeros_like(source)[None], np.ones_like(source)), 0.)


def test_local_shift_tracks_an_observed_patch_and_keeps_uncovered_pixels():
    source = _pattern()
    mask = np.zeros_like(source)
    mask[1:13, 2:12] = 1.
    moved = warp_thumbnails(source[None], (1., 0., 0., 1.))[0]
    inferred, improvement = local_translation(moved,source,mask)
    assert improvement > .025
    np.testing.assert_allclose(inferred, [1., 0.], atol=.26)
    output = warp_local(source, mask[None], [[1., 0.]])
    np.testing.assert_array_equal(output[mask==0], source[mask==0])
    assert not np.array_equal(output[mask>0], source[mask>0])


def test_gallery_descriptor_is_gain_invariant_in_unclipped_regions():
    color = _pattern()[..., None] * np.array([.55, .68, .75])
    weights = np.ones(color.shape[:2], np.float32)
    descriptors = portrait_observation_descriptors(np.stack([color, color*1.3]), weights)
    np.testing.assert_allclose(descriptors[0], descriptors[1], atol=1.e-6)


def test_gallery_descriptor_stays_finite_on_fully_clipped_inputs():
    color = np.stack([np.zeros((16,16,3),np.uint8),np.full((16,16,3),255,np.uint8)])
    descriptors = portrait_observation_descriptors(color, np.ones((16,16)))
    np.testing.assert_array_equal(descriptors, 0.)


def test_local_hypotheses_keep_a_separated_plausible_shift():
    source = _pattern()
    weights = np.ones_like(source)
    observation = warp_thumbnails(source[None], (.55, -.25, 0., 1.))[0]
    best, alternate, gap = local_translation_hypotheses(observation, source, weights,
                                                         [[.55, -.25], [.10, -.20]])
    assert np.linalg.norm(best - [.55, -.25]) < .4
    assert np.linalg.norm(alternate - best) >= .25
    assert 0. <= gap <= .045

def test_duplicate_scores_follow_brightness_and_mirror_without_changing_source():
    reference = _pattern()
    gallery = np.stack((reference*1.35-22., reference[:, ::-1]*.8+14., np.flipud(reference)))
    original = gallery.copy()
    scores = photometric_duplicate_scores(reference, gallery, batch_size=1)
    np.testing.assert_allclose(scores[[0, 1], [0, 1]], 1., atol=1.e-6)
    assert scores[0, 0] > scores[0, 1]
    assert scores[1, 1] > scores[1, 0]
    assert scores[2].max() < .9
    np.testing.assert_allclose(scores, photometric_duplicate_scores(reference, gallery), atol=1.e-6)
    np.testing.assert_array_equal(gallery, original)


def test_duplicate_scores_respect_empty_gallery_and_do_not_match_flat_thumbnails():
    reference = np.zeros((8, 9), np.float32)
    empty = photometric_duplicate_scores(reference, np.zeros((0, 8, 9)))
    assert empty.shape == (0, 2)
    flat = photometric_duplicate_scores(reference, np.ones((2, 8, 9)))
    np.testing.assert_array_equal(flat, np.zeros((2, 2)))
