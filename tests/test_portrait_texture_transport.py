import unittest

import numpy as np

import portrait_texture_transport as m


class TransportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(712)
        cls.bank = rng.integers(0, 256, (32, 384, 320), dtype='u1')
        cls.model = m.PatchPrior(cls.bank)
        cls.base = rng.integers(0, 256, (512, 512, 3), dtype='u1')
        cls.base[64:448, 96:416] = cls.bank[0, ..., None]
        cls.raw = m.CAMERA.forward(cls.base)

    def test_every_patch_index_at_boundaries(self):
        obs = m._gray(self.raw)
        obs[4:28, 6:26] = self.model.low[0]
        for y in (0, 7, 16):
            for x in (0, 6, 14):
                low, t, high = self.model.match(obs, y, x)
                self.assertEqual(len(low), 32)
                np.testing.assert_allclose(low[0], t[0])
                np.testing.assert_array_equal(high[0], self.bank[0, (4+y)*16:(6+y)*16,
                                                              (2+x)*16:(4+x)*16])
                np.testing.assert_allclose(high.reshape(32, 2, 16, 2, 16).mean((2, 4)),
                                           low.reshape(32, 4, 4)[:, 1:3, 1:3])

    def test_no_observed_energy(self):
        low, t, high = self.model.match(m._gray(self.raw), 8, 6)
        mean, noise = m._conditional(low, t, high, .32)
        a = np.vstack([mean, noise]).reshape(-1, 2, 16, 2, 16)
        np.testing.assert_allclose(a.mean((2, 4)), 0., atol=.0001)

    def test_covariance_opposite_signs(self):
        rng = np.random.default_rng(124)
        noise = rng.normal(size=(32, 1024)).astype('f')
        field = noise[0]
        a, b, c = m._project(noise, np.stack([field, -field, 0*field]))
        np.testing.assert_allclose(a, -b, atol=1.e-6)
        self.assertGreater(np.linalg.norm(a), 1.)
        self.assertFalse(c.any())

    def test_uniform_no_spurious_texture(self):
        q = np.ones((32, 16), 'f')*42
        m0, noise = m._conditional(q, q[:1], np.full((32, 32, 32), 99., 'f'), .32)
        self.assertFalse(m0.any() or noise.any())

    def test_end_to_end(self):
        outputs = list(m.variants(self.raw, [self.base]*5, self.model, .32))
        self.assertEqual(len(outputs), 8)
        self.assertFalse(np.array_equal(outputs[-1], outputs[-2]))
        for p in outputs:
            self.assertTrue(m.CAMERA.contains(self.raw, p))
            np.testing.assert_array_equal(p[:128], self.base[:128])
            np.testing.assert_array_equal(p[:, 384:], self.base[:, 384:])

    def test_reject_unpaired_inputs(self):
        with self.assertRaises(ValueError):
            m.PatchPrior(self.bank[:20])
        with self.assertRaises(ValueError):
            m.fields(255-self.raw, [self.base]*5, self.model, .32)
        with self.assertRaises(ValueError):
            self.model.apply(self.raw, np.full((1, 288, 256), np.nan))
        with self.assertRaises(ValueError):
            self.model.apply(self.raw, np.empty((0, 288, 256)), -.1)
