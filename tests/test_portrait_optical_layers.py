import os
import unittest

import numpy as np

import portrait_optical_layers as layer
import portrait_rim_features as model


def landmarks():
    p = np.tile([256., 256.], (98, 1))
    p[60:68] = [192., 222.]
    p[68:76] = [320., 222.]
    p[33:42] = [192., 190.]
    p[42:51] = [320., 190.]
    p[55], p[59] = [229., 287.], [283., 287.]
    p[76], p[82] = [205., 359.], [307., 359.]
    p[90], p[94] = [256., 343.], [256., 357.]
    return p


class Evidence(unittest.TestCase):
    def test_basis(self):
        rng = np.random.default_rng(727)
        for n, size in [(32, 1000), (512, 2000)]:
            image = rng.integers(0, 256, (n, n, 3), dtype=np.uint8)
            v = model.features(image)
            self.assertEqual(v.shape, (size,))
            np.testing.assert_allclose(v, model.features(image[:, ::-1]), atol=2.e-5)

    def test_binary_fit(self):
        rng = np.random.default_rng(73)
        y = np.repeat([0, 1], 12)
        x = rng.normal(size=(24, 1000))+y[:, None]*.2
        head = model.fit(x, y)
        values = x@head['weights']-head['offset']
        self.assertAlmostEqual(values[:12].mean(), 0.)
        self.assertAlmostEqual(values[12:].mean(), 1.)
        with self.assertRaises(ValueError):
            model.fit(x, y*0)
        with self.assertRaises(ValueError):
            model.fit(x*0, y)
        with self.assertRaises(ValueError):
            model.score(np.zeros((512, 512, 3), 'u1'), head)

    def test_distinct(self):
        a = np.zeros((512, 512, 3), 'u1')
        b = a.copy()
        b[190:310:8, 130:250] = 255
        self.assertFalse(layer.distinct(a, b, 0., 1., .3))
        b[190:310:8, 266:380] = 255
        self.assertTrue(layer.distinct(a, b, 0., 1., .3))
        self.assertFalse(layer.distinct(a, b, .32, 1., .3))
        self.assertFalse(layer.distinct(a, b, .28, .32, .3))
        self.assertFalse(layer.distinct(b, b, .01, .32, .3))
        with self.assertRaises(ValueError):
            layer.distinct(a, b, .2, np.nan, .3)


@unittest.skipUnless(os.getenv('PORTRAIT_OPTICS_DLL'), 'Compile the optical operator')
class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.draw = layer.Optics(os.environ['PORTRAIT_OPTICS_DLL'])
        cls.eyes = np.array([[192., 222.], [320., 222.]])

    def test_render_planes(self):
        for lens in layer.LENSES:
            x = self.draw.planes(self.eyes, lens)
            self.assertTrue(x.min() >= 0 and x.max() <= 1)
            self.assertGreater(x[:, :, 0].sum(), 1000)
            np.testing.assert_array_equal(x[:, 1:256], x[:, 511:256:-1])
            self.assertTrue((x[:, :, 2] <= x[:, :, 0]).all())
            self.assertEqual(x[230, 192, 1], 1.)
            self.assertEqual(x[222, 256, 1], 0.)

    def test_geometry_errors(self):
        for bad in ([np.nan]*6, [0.]*6, [42.]*4, [50, 28, 10, 12, 3, 3]):
            with self.assertRaises(ValueError):
                self.draw.planes(self.eyes, bad)
        with self.assertRaises(ValueError):
            self.draw.planes(self.eyes[::-1], layer.LENSES[0])

    def test_replay_and_fixed_area(self):
        from unittest.mock import patch
        img = np.full((512, 512, 3), 141, np.uint8)
        raw = layer.CAMERA.forward(img)
        with patch('portrait_detail_branches.restore', return_value=img):
            pics = list(layer.proposals(raw, img, landmarks(), None, lambda p: p, self.draw))
            with self.assertRaises(ValueError):
                list(layer.proposals(raw+1, img, landmarks(), None, lambda p: p, self.draw))
        self.assertEqual(len(pics), 3)
        for pic in pics:
            self.assertTrue(layer.CAMERA.contains(raw, pic))
            np.testing.assert_array_equal(pic[325:], img[325:])
        self.assertTrue(np.any(pics[0] != pics[1]))
        self.assertTrue(np.array_equal(pics[2], img))

    def test_gain_and_fixed_area(self):
        y, x = np.indices((512, 512))
        base = np.repeat(np.uint8(124.+8.*np.sin(.4*x))[:, :, None], 3, 2)
        raw = layer.CAMERA.forward(base)
        test = base.copy()
        test[192:272] = np.uint8(124.+80.*np.sin(.5*x[192:272]))[..., None]
        proposal = layer.CAMERA.project_smooth(raw, test)
        adjusted, gain = layer.balance(raw, base, proposal)
        self.assertTrue(layer.CAMERA.contains(raw, adjusted))
        self.assertLess(gain, 1.)
        from portrait_texture_alignment import descriptors
        self.assertLessEqual(descriptors(adjusted)[4].std(), 1.30*descriptors(base)[4].std())
        if gain == 0:
            np.testing.assert_array_equal(adjusted, base)
        self.assertEqual(layer.balance(raw, base, base)[1], 1.)
        with self.assertRaises(ValueError):
            layer.balance(raw+1, base, proposal)

    def test_rim_signal(self):
        pic = np.full((512, 512, 3), 195, 'u1')
        mask = self.draw.planes(self.eyes, layer.LENSES[0])
        lower = next(layer.guides(pic, landmarks(), self.draw))
        self.assertGreater(min(layer.arc_strength(lower, mask, self.eyes)), 15.)
        self.assertLess(max(layer.arc_strength(pic, mask, self.eyes)), .01)
        self.assertGreater(layer.glare(lower), layer.glare(pic))
        head = dict(weights=[0.]*2000, offset=0., threshold=.3)
        self.assertFalse(layer.screen_alternative(lower, lower, head))
