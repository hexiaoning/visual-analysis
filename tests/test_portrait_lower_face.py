import numpy as np

from portrait_cascade_guide import cascade_regions
from portrait_lower_face import LOWER_POINTS, limited_lower_face_detail, lower_face_profile, lower_face_registration
from portrait_lower_face import lower_face_support, protected_lower_face
from portrait_preimage import BlockMeanCamera


def face():
    rng = np.random.default_rng(413)
    points = rng.uniform([10., 10.], [54., 54.], size=(98, 2))
    points[60:68] = rng.uniform([19., 19.], [25., 22.], size=(8, 2))
    points[68:76] = rng.uniform([39., 19.], [45., 22.], size=(8, 2))
    points[16] = [32., 51.]
    angle = np.arange(12) * np.pi / 6
    points[76:88] = np.column_stack((32. - 8. * np.cos(angle), 37. + 3. * np.sin(angle)))
    angle = np.arange(8) * np.pi / 4
    points[88:96] = np.column_stack((32. - 6. * np.cos(angle), 37. + 1.5 * np.sin(angle)))
    return points


def test_mouth_height_survives_axis_registration_while_eyes_and_brow_hold():
    target = face()
    donor = target.copy()
    donor[76:96, 1] += 5.
    origin = donor * 1.10 + [3., -2.]
    np.testing.assert_allclose(lower_face_profile(donor), lower_face_profile(origin), atol=1.e-12)
    assert lower_face_profile(donor)[1] > lower_face_profile(target)[1]
    _, aligned, proposed = lower_face_registration(origin, target)
    np.testing.assert_allclose(aligned, donor, atol=1.e-12)
    unchanged = np.setdiff1d(np.arange(98), LOWER_POINTS)
    np.testing.assert_array_equal(proposed[unchanged], target[unchanged])
    np.testing.assert_allclose(proposed[76:96, 1] - target[76:96, 1], .72 * 5.)


def test_every_lower_face_variant_preserves_eye_pixels_and_replays():
    anchor = face()
    alternate = anchor.copy()
    alternate[76:96, 1] += 5.
    y, x = np.indices((64, 64))
    base = np.stack((60 + 2*x, 30 + 3*y, 25 + 2*x + y), axis=-1).astype(np.uint8)
    donor = base[:, ::-1].copy()
    camera = BlockMeanCamera(4)
    observed = camera.forward(base)
    support = lower_face_support(anchor, base.shape[:2])
    eyes = cascade_regions(anchor, base.shape[:2])["eyes"] > 0.
    assert not np.any(support[eyes])
    result = protected_lower_face(camera, observed, base, donor, anchor, alternate, support)
    for pixels in result.values():
        np.testing.assert_array_equal(pixels[support == 0.], base[support == 0.])
        np.testing.assert_array_equal(camera.forward(pixels), observed)
        assert np.any(pixels[support > 0.] != base[support > 0.])
    geometry = result["geometry"]
    textured = limited_lower_face_detail(camera, geometry, donor, anchor, alternate, support)
    np.testing.assert_array_equal(textured[support == 0.], base[support == 0.])
    np.testing.assert_array_equal(camera.blocks(textured).sum(axis=1), camera.blocks(geometry).sum(axis=1))
    assert np.abs(textured.astype(np.int16) - geometry).max() <= 16
