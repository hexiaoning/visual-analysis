import unittest
from unittest.mock import patch

import numpy as np

import portrait_texture_latents as texture


def landmarks():
    pts = np.zeros((98, 2), dtype=float)
    pts[60:68] = [192, 230]
    pts[68:76] = [320, 230]
    pts[76:88] = [256, 350]
    pts[76], pts[82] = [208, 350], [304, 350]
    pts[79], pts[85] = [256, 339], [256, 361]
    return pts


class LocalTextures(unittest.TestCase):
    def test_contrasts(self):
        codes = np.zeros((16, 16, 512), 'f')
        codes[:8] = 1
        pair = (range(8), range(8, 16))
        v = texture.fit(codes, [pair, pair[::-1]])
        self.assertTrue(np.array_equal(v[0], -v[1]))
        self.assertFalse(v[:, :2].any())
        self.assertEqual(float(v[0, 7].min()), 1.)
        for wrong in (range(7), range(-1, 7), range(1, 9), [0]*8, range(17, 26)):
            with self.assertRaises(ValueError):
                texture.fit(codes, [(wrong, pair[1]), pair])

    def test_support(self):
        masks = texture.masks(landmarks())
        self.assertGreater(masks[0, 395, 256], .95)
        self.assertGreater(masks[1, 145, 256], .95)
        self.assertTrue((masks >= 0).all() and (masks.sum(0) <= 1.00001).all())
        for x, y in ((192, 230), (320, 230), (256, 350), (0, 0)):
            self.assertFalse(masks[:, y, x].any())

    def test_replay_and_fallback(self):
        raw = np.full((32, 32, 3), 128, 'u1')
        guide = np.full((512, 512, 3), 128, 'u1')
        code = np.zeros((1, 16, 512), 'f')
        texture_map = np.indices((512, 512))[1] % 2 * 2 - 1
        calls = []

        def decode(features):
            self.assertIs(features[1], guide)
            calls.append(1)
            return (guide + int(features[0].mean()*8)*texture_map[:, :, None]).astype('u1')

        def sample(v):
            return list(texture.views(raw, guide, lambda x: (code, x), decode, None, v))

        vectors = np.ones((2, 16, 512), 'f')
        with patch.object(texture, 'locate', return_value=landmarks()):
            views = sample(vectors)
            self.assertEqual(tuple(x[0] for x in views), texture.LABELS)
            self.assertEqual(len(calls), 3)
            for _, img, _ in views:
                total = img.reshape(32, 16, 32, 16, 3).sum((1, 3))
                np.testing.assert_array_equal((total+128)//256, raw)
            self.assertEqual(len(sample(vectors*0)), 1)
        with patch.object(texture, 'locate', return_value=np.zeros((98, 2))):
            self.assertEqual(len(sample(vectors)), 1)
        with self.assertRaises(ValueError):
            sample(vectors*np.nan)
