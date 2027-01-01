import unittest
import numpy as np

from portrait_motion_modes_1017 import choose, displacement, modes, retain


class Exposure(unittest.TestCase):
    def test_static(self):
        x = np.zeros((512, 512, 3), 'uint8')
        f = displacement(np.zeros((4, 512, 512), 'uint8'))
        b = modes([f], 1)
        pics, stats = choose(x, x, b)
        self.assertEqual(len(pics), 1)
        self.assertEqual(stats['gain'], 0.)
        self.assertEqual(retain(x, pics, None), [0])

    def test_reverse(self):
        rng = np.random.default_rng(42)
        frames = rng.integers(0, 256, (4, 512, 512), 'uint8')
        np.testing.assert_allclose(displacement(frames), -displacement(frames[::-1]))

    def test_both_directions(self):
        import cv2
        y, x = np.indices((512, 512))
        pic = np.repeat(((x//12 % 2)*255).astype('uint8')[..., None], 3, axis=2)
        raw = cv2.GaussianBlur(pic, (25, 25), 6.)
        basis = np.zeros((1, 16, 16, 2), 'f')
        basis[0, :, :, 0] = 1.
        a, r = choose(raw, pic, basis)
        b, _ = choose(raw, pic, -basis)
        self.assertGreater(r['gain'], 0.)
        self.assertEqual(len(a), 3)
        np.testing.assert_array_equal(a[1], b[2])
        np.testing.assert_array_equal(a[2], b[1])
        self.assertEqual(retain(raw, a, lambda p: 0.), [0])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            modes([np.zeros((2, 2))], 1)
        with self.assertRaises(ValueError):
            displacement(np.zeros((3, 512, 512), 'uint8'))

    def test_conditioning(self):
        from portrait_motion_modes_1017 import motion_model, conditioned
        rng = np.random.default_rng(47)
        imgs = rng.integers(0, 256, (9, 512, 512, 3), 'uint8')
        fields = rng.normal(0, 2, (9, 16, 16, 2)).astype('f')
        model = motion_model(imgs, fields)
        np.testing.assert_allclose(model[2][:, :-1].mean(0), 0., atol=1.e-6)
        pics, info = conditioned(imgs[0], imgs[1], model)
        self.assertEqual(len(pics), 3)
        np.testing.assert_array_equal(pics[0], imgs[1])
        self.assertTrue(0 < info['amplitude'] <= 6.)
        self.assertFalse(np.array_equal(pics[1], pics[2]))
        from portrait_motion_modes_1017 import hybrid
        extra, stats = hybrid(imgs[0], imgs[1], model)
        self.assertEqual(info['mode'], stats['mode'])
        self.assertIn(len(extra), (1, 3))
        with self.assertRaises(ValueError):
            motion_model(imgs[:-1], fields)