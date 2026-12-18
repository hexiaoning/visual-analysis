import unittest
from unittest.mock import patch

import numpy as np

import portrait_brow_eye_budget as guard
from portrait_preimage import BlockMeanCamera
from test_portrait_appearance_bands import example


class BrowEyeBudgetTests(unittest.TestCase):
    def test_shared_cost(self):
        movement = np.array([1., 1., .2, .1, .3, -.1])
        state = [14., 30., 45., 90., 20., 2.]
        value = guard.constrain(movement, state)
        scaled = value[:2]*guard.joint.S[:2]/[.145*14., .35*14.]
        self.assertAlmostEqual(float(np.linalg.norm(scaled)), 1.)
        self.assertLess(value[0], guard.constrain([1., 0., 0., 0., 0., 0.], state)[0])
        np.testing.assert_array_equal(movement[2:], value[2:])
        np.testing.assert_allclose(guard.constrain(value, state), value)

    def test_brow_clearance(self):
        lift = [0., 1., 0., 0., 0., 0.]
        def amplitude(d):
            return guard.constrain(lift, [18., d, 55., 103., 12., 7.])[1]
        self.assertLess(amplitude(16.), amplitude(40.))
        with self.assertRaises(ValueError):
            amplitude(np.inf)

    def test_replay_and_unaltered_trials(self):
        rng = np.random.default_rng(709)
        image = rng.integers(75, 151, (512, 512, 3), 'u1')
        raw = BlockMeanCamera(16).forward(image)
        plans = [dict(parent=0, motion=[float(i%2), 1.*(i%2), 0., 0., 0., 0.], center=[0.]*6)
                 for i in range(8)]
        with patch.object(guard.joint.stats, 'locate', return_value=example()):
            trials = list(guard.revise(raw, [image]*5, [image]*8, plans, None))
        self.assertEqual(len(trials), 8)
        for i, (p, row) in enumerate(trials):
            self.assertTrue(BlockMeanCamera(16).contains(raw, p))
            self.assertEqual(row['revised'], bool(i%2))
            if not i%2:
                np.testing.assert_array_equal(p, image)
        with self.assertRaises(ValueError):
            list(guard.revise(raw, [image]*5, [image]*8, plans[:-1], None))
