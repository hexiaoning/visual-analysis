import unittest
from unittest.mock import patch

import numpy as np

from portrait_coherence_1202 import directional, generate, motion_support, refine


class Coherence(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((512, 512, 3), 112, np.uint8)

    def test_axis_sign(self):
        x = np.random.default_rng(13).normal(size=(64,64)).astype('f')
        axis = np.float32([25, -4])
        np.testing.assert_allclose(directional(x, axis, 4), directional(x, -axis, 4))
        np.testing.assert_array_equal(axis, [25, -4])
        with self.assertRaises(ValueError):
            directional(x, [0, 0], 4)

    def test_constant(self):
        pair = np.stack([self.raw]*2)
        np.testing.assert_array_equal(refine(self.raw, pair, [4,1], pair), pair)
        with self.assertRaises(ValueError):
            refine(self.raw, pair, [4,1], pair[:1])

    def test_screen(self):
        self.raw[:] = (127 + 80*np.cos(np.arange(512)*np.pi/2))[None,:,None]
        self.assertGreater(motion_support(self.raw)['periodicity'], .05)
        with patch('portrait_relative_sweep_1201.propose') as motion:
            _, report = generate(self.raw, lambda x:x, lambda x,z:dict(rows=[], links=[]),
                                 [1]*4, .8)
            motion.assert_not_called()
            self.assertEqual(report['branch'], 'direct')

    def test_known_sweep(self):
        x = np.random.default_rng(19).normal(127,45,self.raw.shape)
        raw = np.mean([np.roll(x, (k,4*k), axis=(0,1)) for k in range(-3,4)], axis=0)
        evidence = motion_support(raw.clip(0,255).astype('u1'))
        self.assertTrue(evidence['use'], evidence)

    def test_mild_must_pass_independent_checks(self):
        from portrait_coherence_1202 import fallback
        row = dict(clear=True, feature=.995, detector=.8, eye=.9, train=.9,
                   raw_eye=.9, raw_other=.9, match=.992, clarity=2.,
                   inner=[.8]*4, periodicity=.02)
        def assess(raw, z):
            return dict(rows=[row], links=[])
        with patch('portrait_display_probes_1115.clarity', return_value=-1.):
            args = (self.raw, self.raw+10, dict(periodicity=.025), assess, [1]*4, .8, {})
            bank, result = fallback(*args)
            self.assertEqual(result['branch'], 'mild')
            np.testing.assert_array_equal(bank[0], self.raw)
            row['feature'] = .8
            bank, result = fallback(*args)
            self.assertEqual(result['branch'], 'direct')
            np.testing.assert_array_equal(bank[0], self.raw+10)