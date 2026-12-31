import unittest

import numpy as np
import openvino as ov
from openvino import opset13 as op

from portrait_spatial_conditions import decode, spatial_decoder, registered, average_exposure


class SpatialConditionsTest(unittest.TestCase):
    def test_separate_paths(self):
        x = op.parameter([1, 16, 512], np.float32)
        codes = op.relu(x, name='/network/Reshape_1')
        model = ov.Model([op.add(x, op.multiply(codes, np.float32(j))) for j in range(16)], [x])
        net = ov.Core().compile_model(spatial_decoder(model), 'CPU')
        original = np.ones((1, 16, 512), 'f')
        outputs = net([original*3, original*2])
        for j in range(16):
            np.testing.assert_array_equal(outputs[j], original*(3+2*j))

    def test_shared_code_and_channels(self):
        p = np.zeros((512, 512, 3), 'uint8')
        calls = []

        def encode(image):
            self.assertIs(image, p)
            calls.append(image)
            return np.ones((1, 16, 512), 'f')

        def generate(image, code):
            self.assertEqual(code.mean(), 1.)
            result = np.zeros((1, 3, 512, 512), 'f')
            result[:, 0] = image[0, 0, 0]
            result[:, 2] = -1
            return result

        result = decode(p, [p+1]*4, encode, generate)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(result), 5)
        np.testing.assert_array_equal(result[0][0, 0], [0, 128, 128])
        np.testing.assert_array_equal(result[1][0, 0], [0, 128, 255])
        with self.assertRaises(ValueError):
            decode(p, [p], encode, generate)
        with self.assertRaises(ValueError):
            decode(p, [p]*4, lambda _: np.full((1, 16, 512), np.nan), generate)

    def test_identity_registration(self):
        raw = np.random.default_rng(860).integers(0, 256, (512, 512, 3), dtype='uint8')
        np.testing.assert_array_equal(registered(raw, raw, raw), raw)
        with self.assertRaises(ValueError):
            registered(raw, raw[:2], raw)

    def test_exposure(self):
        frames = [np.full((512, 512, 3), i, 'uint8') for i in (10, 100, 140, 230)]
        np.testing.assert_array_equal(average_exposure(frames), 120)
        np.testing.assert_array_equal(average_exposure(frames[::-1]), 120)
        with self.assertRaises(ValueError):
            average_exposure(frames[:2])
