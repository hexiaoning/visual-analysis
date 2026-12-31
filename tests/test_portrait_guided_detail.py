import unittest
import numpy as np
from portrait_guided_detail import guided_versions, shadow_tone, consensus


class GuidedDetailTests(unittest.TestCase):
    def setUp(self):
        self.x = np.full((512, 512, 3), 100, dtype=np.uint8)
        self.x[:, 256:] = 160

    def test_no_support(self):
        flat = np.full_like(self.x, 127)
        a, _, c = guided_versions(flat, self.x, self.x)
        np.testing.assert_array_equal(a, flat)
        self.assertGreater(c.std(), 0.)

    def test_conflicting_edges(self):
        source = self.x.copy()
        source[:, 256:] = 190
        a, _, _ = guided_versions(self.x, source, 255-source)
        np.testing.assert_array_equal(a, self.x)

    def test_no_change_of_chroma(self):
        x = self.x.copy()
        x[:, :, 2] += 12
        for y in guided_versions(x, self.x, self.x):
            self.assertEqual(y.dtype, np.uint8)
            self.assertTrue((y[:, :, 2]-y[:, :, 0] == 12).all())

    def test_brightness_step(self):
        base = np.full_like(self.x, 30)
        guide = np.full_like(self.x, 150)
        lifted = shadow_tone(base, guide, guide)
        self.assertTrue((lifted == 132).all())
        np.testing.assert_array_equal(shadow_tone(self.x, self.x, self.x), self.x)

    def test_consensus_symmetric(self):
        source = np.roll(self.x, 1, axis=1)
        a = consensus(self.x, self.x, source)
        b = consensus(self.x, source, self.x)
        np.testing.assert_array_equal(a, b)

    def test_input_shape(self):
        with self.assertRaises(ValueError):
            guided_versions(self.x, self.x, self.x[1:])
