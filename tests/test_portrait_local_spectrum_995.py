import unittest

import cv2
import numpy as np

from portrait_local_spectrum_995 import (decode_endpoints, describe, example,
                                         shadows, spectra, transport)


class LocalSpectrumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gray = np.random.default_rng(995).integers(0, 190, (512, 512), dtype='u1')
        cls.model = example(cls.gray, np.stack([cls.gray]*4))

    def test_identity(self):
        delta = transport(self.gray, self.model, 4)
        self.assertEqual(delta.shape, (4, 512, 512))
        self.assertLess(np.max(abs(delta)), .01)

    def test_no_invention_on_flat_patch(self):
        y = np.full_like(self.gray, 132)
        self.assertLess(np.max(abs(transport(y, self.model, 2))), .01)

    def test_dc_and_validation(self):
        np.testing.assert_allclose(describe(spectra(self.gray)),
                                   describe(spectra(self.gray+20)), atol=.001)
        with self.assertRaises(ValueError):
            transport(self.gray, self.model, 0)
        with self.assertRaises(ValueError):
            example(self.gray, self.gray[None])

    def test_decoder_independent_of_middle_frames(self):
        x = cv2.cvtColor(self.gray, cv2.COLOR_GRAY2BGR)
        bank = np.stack([x]*6)
        before = bank.copy()
        out = decode_endpoints(bank, lambda p: p)
        np.testing.assert_array_equal(bank, before)
        bank[3:5] = 0
        np.testing.assert_array_equal(out, decode_endpoints(bank, lambda p: p))

    def test_shadow_curve(self):
        ramp = np.zeros((512, 512, 3), 'u1')
        ramp[:128] = (np.arange(512)//2)[None, :, None]
        y = shadows(ramp)
        self.assertEqual(int(y[0, -1, 0]), 255)
        self.assertEqual(int(y[0, 0, 0]), 0)
        self.assertTrue(np.all(np.diff(y[0, :, 0].astype(int)) >= 0))
        np.testing.assert_array_equal(shadows(255-ramp), 255-ramp)