import unittest

import cv2
import numpy as np

import portrait_shared_appearance as shared
import portrait_spectral_source as source
from portrait_screen_alternatives import band


class SharedAppearanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(824)
        cls.a, cls.b = [
            cv2.resize(rng.integers(60, 190, (76, 76, 3), dtype=np.uint8),
                       (512, 512), interpolation=cv2.INTER_CUBIC)
            for _ in range(2)
        ]
        cls.flat = np.full_like(cls.a, 130)

    def test_spectral_source_never_adds_a_face_to_a_constant(self):
        np.testing.assert_array_equal(source.render(self.flat), self.flat)
        self.assertEqual(shared.propose(self.flat, [self.flat]), [])

    def test_contrast_change_is_not_a_distinct_appearance(self):
        other = np.uint8(self.a.astype(float) * .75)
        def signature(x):
            return band(x, (1.4, 7.)), band(x, (3.5, 11.))
        self.assertFalse(shared.separated(signature(self.a), signature(other)))
        self.assertTrue(shared.separated(signature(self.a), signature(self.b)))

    def test_prefer_two_mutually_distinct_proposals_to_a_single_central_one(self):
        records = {i: dict(correlation=c, min=.8) for i, c in enumerate([1., .95, .93])}
        tests = {(0, 1): False, (0, 2): False, (1, 2): True}
        self.assertEqual(shared.select(records, tests), (1, 2))
        self.assertEqual(shared.select(records, tests, (0,)), (0,))
        self.assertEqual(shared.select({}, {}), ())

    def test_correction_does_not_depend_on_view_order(self):
        a = shared.correction(self.a, [self.a, self.b])
        b = shared.correction(self.a, [self.b, self.a])
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(a).all())
        self.assertEqual(float(np.abs(a[0]).max()), 0.)
        self.assertLessEqual(float(np.abs(a).max()), 28.41)

    def test_shared_correction_preserves_pairwise_differences_before_clipping(self):
        d = shared.correction(self.flat, [self.a, self.b])
        a, b = (np.rint(im.astype(np.float32) + d) for im in (self.a, self.b))
        np.testing.assert_allclose(a-b, self.a.astype(float)-self.b, atol=1.)

    def test_repeated_views_do_not_count_as_multiple_appearances(self):
        raw = self.a.copy()
        views = [self.a.copy(), self.a.copy()]
        rows = shared.propose(raw, views)
        self.assertEqual(len(rows), 1)
        self.assertTrue(shared.supported(rows[0][2]))
        np.testing.assert_array_equal(raw, self.a)
        np.testing.assert_array_equal(views[0], self.a)

    def test_grain_fallback_retains_coherent_edges_and_does_not_amplify_flat_images(self):
        window = np.s_[188:394, 148:366]
        for strength, grain in ((7., 3.), (8., 6.), (9., .1)):
            self.assertIs(shared._limit_grain(self.a, self.b, grain, window, strength), self.b)
        self.assertIs(shared._limit_grain(self.flat, self.b, 3., window, 9.), self.b)

    def test_grain_fallback_preserves_supported_results(self):
        window = np.s_[188:394, 148:366]
        raw = self.a.copy()
        raw[::2] += 5
        raw[1::2] -= 5
        original = raw.copy()
        candidate = shared._limit_grain(raw, self.b, 5., window, 9.)
        self.assertIsNot(candidate, self.b)
        self.assertTrue(shared.supported(shared.measure(raw, candidate)))
        self.assertGreaterEqual(band(candidate, (.65, 2.2))[window].std(), 1.2)
        self.assertIs(shared._limit_grain(raw, candidate, 5., window, 9.), candidate)
        np.testing.assert_array_equal(raw, original)

    def test_invalid_inputs(self):
        for views in ([], [self.a]*5, [self.a[:64]], [self.a.astype(float)]):
            with self.assertRaises(ValueError):
                shared.propose(self.a, views)
        with self.assertRaises(ValueError):
            source.render(self.a[:, :, 0])

    def test_recheck_scale_and_center(self):
        def check(view):
            size = len(view)
            scale = 512/size
            if size == 192:
                scale *= 1.4
            matrix = [[scale, 0., 0.], [0., scale, 0.]]
            return None, dict(source_to_face=matrix)
        self.assertTrue(shared.face_confirmed(self.a, check))
        self.assertFalse(shared.face_confirmed(self.a, lambda v: (None, dict(
            source_to_face=[[512/len(v), 0., 88.], [0., 512/len(v), 0.]]))))

    def test_unconfirmed_crop_cannot_trigger_synthesis(self):
        def detect(view):
            if view is self.a:
                return self.a, dict(score=.7)
            raise ValueError('No face could be aligned.')
        result = shared.study(self.a, detect, lambda v: self.fail("unexpected model call"))
        self.assertTrue(result["unconfirmed"])
        self.assertEqual(result["rows"], [])
        self.assertEqual(result["tested"], 0)

    def test_real_detector_errors_are_not_treated_as_absence(self):
        def broken(view):
            raise ValueError("Invalid network")
        with self.assertRaisesRegex(ValueError, "Invalid network"):
            shared.face_confirmed(self.a, broken)
