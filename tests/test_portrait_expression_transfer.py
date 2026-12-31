import unittest

import numpy as np

from portrait_expression_transfer import ROI, encode, learn, pair, variations


class ExpressionTransferTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(20).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        self.mask = np.ones((512, 512), bool)

    def test_symmetric_observation(self):
        signal = np.full((312, 368), 75., dtype='f')
        a, b = pair(self.image, signal, 2.)
        np.testing.assert_array_equal(a.astype(int)+b, 2*self.image.astype(int))
        np.testing.assert_array_equal(a[:144], self.image[:144])
        self.assertGreater(np.count_nonzero(a[ROI] != b[ROI]), 0)

    def test_time_reversal_and_video_weighting(self):
        images = [np.roll(self.image, i, axis=0) for i in (-2, -1, 1, 2)]
        sample = encode(self.image, images, self.mask)[None]
        self.assertGreater(np.linalg.norm(sample), 0)
        rev = encode(self.image, images[::-1], self.mask)[None]
        both = learn([rev, sample*0])
        np.testing.assert_allclose(both, learn([np.repeat(sample, 5, axis=0), sample*0]),
                                   atol=1.e-9)
        changes = variations(self.image, both)
        self.assertEqual(changes.shape, (4, 312, 368))
        self.assertTrue(np.all(np.isfinite(changes)))

    def test_no_motion(self):
        no_motion = encode(self.image, [self.image]*4, self.mask)
        self.assertFalse(no_motion.any())
        modes = variations(self.image, learn([no_motion[None]]))
        self.assertFalse(modes.any())
        with self.assertRaises(ValueError):
            variations(self.image, -np.eye(48))
        with self.assertRaises(ValueError):
            encode(self.image, [self.image]*4, ~self.mask)
        with self.assertRaises(ValueError):
            pair(self.image, modes[0], -1)
