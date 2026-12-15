"""The optional residual branch must never require a reference at inference."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts import portrait_contour_correction as model
from scripts import portrait_contour_inverse as inverse
from scripts import portrait_contour_optics as optics


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        self.anchor = np.full((96, 96, 3), 100., 'f')
        self.raw = self.anchor.astype('uint8')
        self.kernel = inverse._gaussian(.7)

    def test_signed_consensus(self):
        a = np.broadcast_to(np.float32([-2., 1., 2.]), self.anchor.shape)
        b = np.broadcast_to(np.float32([-1., -3., 2.5]), self.anchor.shape)
        c = model.consensus(self.anchor, a, b)
        self.assertTrue((c == [-1., 0., 2.]).all())
        self.assertTrue(np.array_equal(c, model.consensus(self.anchor, b, a)))
        with self.assertRaises(ValueError):
            model.consensus(self.anchor, a, b[:, 1:])

    def test_camera_projection(self):
        patch = np.indices((96, 96)).sum(0) % 2
        delta = np.repeat(patch[:, :, None], 3, axis=2).astype('f')
        residual = model.weak_component(delta, self.kernel)
        self.assertLess(abs(residual.mean()), .01)
        self.assertGreater(residual.std(), .1)
        self.assertLess(np.linalg.norm(inverse.convolve(residual, self.kernel)),
                        np.linalg.norm(inverse.convolve(delta, self.kernel)))

    def test_bad_model_does_not_load(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'invalid.onnx'
            p.write_bytes(b'not model weights')
            with self.assertRaises(ValueError):
                model.Correction(p)

    def test_backend_fallback_and_reuse(self):
        calls = []

        def compile_device(device):
            calls.append(device)
            if device == 'GPU':
                raise RuntimeError('GPU unavailable')
            return lambda _: np.ones((1, 6, 96, 96), 'f'), 'CPU'

        with patch.object(Path, "read_bytes", return_value=b''), patch.object(
                model, 'MODEL_SHA256', model.sha256(b'').hexdigest()):
            net = model.Correction('model.onnx')
        with patch.object(net, '_compile', side_effect=compile_device):
            for _ in range(2):
                a, b = net(self.raw, self.anchor, self.kernel)
                self.assertTrue((a == 5).all() and (b == 5).all())
        self.assertEqual(calls, ['GPU', 'CPU'])
        self.assertEqual(net.device, 'CPU')

    def test_projection_rejects_invalid_ridge(self):
        with self.assertRaises(ValueError):
            model.weak_component(self.anchor, self.kernel, 0.)

    def test_bad_replay_parameters(self):
        with self.assertRaises(ValueError):
            inverse.replay_candidate(self.raw, self.kernel, self.anchor, 0.)

    def test_gaussian_fallback_never_uses_network(self):
        self.raw[45:47] = 80
        with patch.object(optics, 'estimate', return_value={'family': 'disk', 'radius': 2.2}), \
                patch.object(optics, 'recover', return_value=self.anchor), \
                patch.object(optics, 'replay_candidate', return_value=None), \
                patch.object(optics, 'reconstruct', return_value=None):
            def forbidden(*_):
                self.fail('Model cannot replace a rejected baseline')
            self.assertIsNone(optics.predict(self.raw, forbidden))


if __name__ == '__main__':
    unittest.main()
