import unittest
from unittest.mock import patch

import numpy as np

import portrait_texture_shape_sampler as j


class JointTransportTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((32, 32, 3), 96, 'u1')
        self.p = np.full((512, 512, 3), 96, 'u1')

    def test_invalid_count(self):
        with self.assertRaises(ValueError):
            list(j.variants(self.raw, self.p, [self.p]*4, {}, None))

    def test_reject_unregistered_motion(self):
        with self.assertRaises(ValueError):
            list(j.variants(self.raw, self.p, [self.p]*4+[self.p+1], {}, None))

    def test_predict_routes(self):
        parents = [self.p+i for i in range(5)]
        textures = [self.p+i for i in range(8)]
        with patch.object(j.pose.aperture, 'predict', return_value=parents), \
             patch.object(j.gradient, 'variants', return_value=textures), \
             patch.object(j, 'variants', return_value=[(p, {}) for p in textures]) as moves, \
             patch.object(j.gradient, 'select', return_value=dict(ids=[0], expanded=[0, 12])):
            a = j.predict(self.raw, None, None, None, None, .32, {}, None)
            b = j.predict(self.raw, None, None, None, None, .32, {}, None, high_recall=True)
        self.assertEqual(len(a), 1)
        self.assertEqual(len(b), 2)
        self.assertEqual(b[1][0], 'shape-texture-8')
        self.assertIs(b[1][1], textures[7])
        self.assertEqual(list(map(id, moves.call_args.args[2])), list(map(id, textures[1:6])))
