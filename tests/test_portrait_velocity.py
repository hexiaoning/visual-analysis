import unittest
import numpy as np

from portrait_preimage import BlockMeanCamera
import portrait_velocity as velocity


class VelocityTest(unittest.TestCase):
    def setUp(self):
        self.raw = np.random.default_rng(17).integers(20, 235, (32, 32, 3), np.uint8)
        self.base = self.raw.repeat(16, axis=0).repeat(16, axis=1)

    def test_mean_free_pairs(self):
        called = []

        def run(x):
            self.assertEqual(x.shape, (5, 24, 32, 32))
            np.testing.assert_allclose(x[:, :16].sum(1), 0., atol=4e-6)
            np.testing.assert_array_equal(x[1:3, :16], -x[3:, :16])
            np.testing.assert_array_equal(x[0, 16:21], velocity.condition(self.raw))
            called.append(x[0, -2, 0, 0])
            return np.zeros_like(x[:, :16])

        f = velocity.fields(self.raw, run, pairs=2, steps=6)
        self.assertEqual(len(called), 6)
        self.assertTrue(np.all(np.diff(called) < 0))
        np.testing.assert_allclose(f.reshape(5, 32, 4, 32, 4).mean((2, 4)), 0., atol=2e-6)
        np.testing.assert_array_equal(f[1:3], -f[3:])
        self.assertEqual(np.max(abs(f[0])), 0)

    def test_single_observation_replay(self):
        def run(x):
            return .15*x[:, :16]

        def decode(guide):
            self.assertTrue(BlockMeanCamera(16).contains(self.raw, guide))
            return guide

        def sample(seed):
            return list(velocity.generate(self.raw, self.base, run, decode,
                                          seed=seed, pairs=1, steps=4))
        a = sample(1)
        self.assertEqual(len(a), 3)
        np.testing.assert_array_equal(a, sample(1))
        self.assertFalse(np.array_equal(a[1], sample(2)[1]))
        for p in a:
            self.assertTrue(BlockMeanCamera(16).contains(self.raw, p))
            np.testing.assert_array_equal(p[:128], self.base[:128])
        self.assertFalse(np.array_equal(a[1], a[2]))

    def test_invalid(self):
        for bad in (self.raw[:1], self.raw.astype(float), None):
            with self.assertRaises(ValueError):
                velocity.condition(bad)
        for kwargs in (dict(pairs=0), dict(steps=True), dict(seed=-1)):
            with self.assertRaises(ValueError):
                velocity.fields(self.raw, None, **kwargs)
        for f in (lambda x:x, lambda x:x[:, :16]*np.nan):
            with self.assertRaises(ValueError):
                velocity.fields(self.raw, f)
        with self.assertRaises(ValueError):
            list(velocity.generate(self.raw, self.base*0, None, None))
        with self.assertRaises(ValueError):
            velocity.append([self.base], np.zeros((1, 98, 2)), [1], [], None)

    def test_direction_and_layout(self):
        def run(x):
            result = np.zeros_like(x[:, :16])
            result[:, 1] = 1.
            result[:, 14] = -1.
            return result
        f = velocity.fields(self.raw, run, pairs=1, steps=2)
        self.assertLess(f[0, 0, 1], -10.)
        self.assertGreater(f[0, 3, 2], 10.)
        self.assertEqual(np.count_nonzero(f[0]), 2048)

    def test_optional_refinement_rechecks_candidates(self):
        from unittest.mock import patch
        import portrait_phase_selection as phase
        import portrait_mark_alternatives as correction

        prior = [self.base]
        new = [self.base.copy() for _ in range(3)]
        alt = [self.base.copy() for _ in range(3)]
        with (patch.object(phase.previous, 'generate', side_effect=lambda *a:(prior, {}, ['base'])),
              patch.object(phase, 'extend', return_value=(prior, {'points': []})),
              patch.object(phase, 'protect', return_value={'ids': [0]}),
              patch.object(velocity, 'generate', return_value=new),
              patch.object(correction, 'alternatives', return_value=[(p, []) for p in alt]) as adjust,
              patch.object(velocity, 'append', return_value={'ids': [0, 2]}) as choose):
            plain = velocity.predict(self.raw, *([None]*10))
            self.assertIs(plain[1][1], new[1])
            adjust.assert_not_called()
            cleaned = velocity.predict(self.raw, *([None]*10), refine=True)
            self.assertIs(cleaned[1][1], alt[1])
            self.assertIs(choose.call_args.args[3][1], alt[1])
            self.assertEqual([q for q, _ in cleaned], ['base', 'refined-2'])
