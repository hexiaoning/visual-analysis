import unittest

import numpy as np

from portrait_batch_features import BatchFeatures


class BatchTest(unittest.TestCase):
    def test_padded_last_batch_and_rgb(self):
        batch = object.__new__(BatchFeatures)
        batch.batch = 4
        calls = []

        def forward(inputs):
            x, = inputs
            calls.append(x.shape)
            return [x[:, :, 0, 0]]

        batch.network = forward
        photos = [np.full((112, 112, 3), (3, 4, i), 'uint8') for i in range(7)]
        out = batch.vectors(photos, np.eye(2, 3))
        target = np.asarray([[i, 4., 3.] for i in range(7)])
        np.testing.assert_allclose(out, target/np.linalg.norm(target, axis=1, keepdims=True),
                                   rtol=1.e-6)
        self.assertEqual(calls, [(4, 3, 112, 112)]*2)
        with self.assertRaises(ValueError):
            batch.vectors([], np.eye(2, 3))
        with self.assertRaises(ValueError):
            batch.vectors([photos[0]*0], np.eye(2, 3))
