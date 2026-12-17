import unittest
from unittest.mock import patch
import numpy as np
import portrait_glare_hypotheses as views
import portrait_exposure_stripe as stripe


class StripeTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((512, 512), dtype='f')
        self.band = .56*np.exp(-.5*((y-235.+.04*(x-256.))/13.)**2)
        self.source = np.full((512, 512, 3), (40, 54, 113), np.uint8)
        self.shaded = np.uint8(self.source*(1.-self.band[:, :, None]))

    def test_flat_and_local_lines_are_not_stripes(self):
        self.assertIsNone(stripe.scan(self.source))
        p = self.source.copy()
        p[:, 100:400] = self.shaded[:, 100:400]
        self.assertIsNone(stripe.scan(p))
        self.assertIsNone(stripe.scan(np.roll(self.shaded, -66, axis=0)))
        with self.assertRaises(ValueError):
            stripe.scan(self.source[:400])

    def test_detect_orientation_and_replay(self):
        p = self.shaded.copy()
        clean, info = stripe.scan(p)
        self.assertEqual(info['blocks'], 14)
        self.assertEqual(info['slope'], .04)
        self.assertLessEqual(abs(info['center']-235), 1)
        # The correction also changes exposure, so compare fractional
        # contrast across the band in each channel at equal exposure.
        before = np.abs(1.-p[235, 240]/p[120, 240])
        after = np.abs(1.-clean[235, 240]/clean[120, 240])
        self.assertTrue(np.all(after < .2*before))
        out = stripe.reapply(clean, info)
        self.assertLessEqual(int(np.max(np.abs(out.astype(int)-p))), 2)
        np.testing.assert_array_equal(p, self.shaded)

    def test_stripe_cannot_make_a_flat_field_a_face(self):
        self.assertIsNone(views.stripe_candidate(self.shaded, lambda p: np.zeros_like(p)))

    def test_sufficient_stripe_evidence_does_not_require_red_cast(self):
        neutral = self.shaded[:, :, 2:3].repeat(3, axis=2)
        self.assertFalse(list(views.diffuse_guides(neutral)))
        self.assertIsNotNone(stripe.scan(neutral))
        result = ('stripe', neutral, {}, neutral)
        with patch.object(views, 'degrid', return_value=neutral), \
                patch.object(views, 'stripe_candidate', return_value=result):
            self.assertEqual(views.predict(neutral, None, None)[0][0], 'stripe')
