import unittest

import numpy as np
from portrait_joint_structure_1001 import predict


class JointInference(unittest.TestCase):
    def test_pad(self):
        raw = np.zeros((48, 48), 'uint8')
        raw[15:30] = 255

        def fake(inputs):
            self.assertEqual(inputs[0].shape, (1, 1, 72, 72))
            return [np.repeat(inputs[0], 4, axis=1)]

        out = predict(raw, fake)
        self.assertEqual(out.shape, (48, 48, 4))
        self.assertGreater(out[15, 24, 0], 0)
        self.assertLess(out[14, 24, 0], 0)
        self.assertLessEqual(np.max(abs(out)), 42.)

    def test_input(self):
        with self.assertRaises(ValueError):
            predict(np.ones((48, 52), 'uint8'), None)

    def test_corrupt(self):
        with self.assertRaises(ValueError):
            predict(np.ones((48, 48), 'uint8'),
                    lambda x: [np.full((1, 4, 72, 72), np.nan)])