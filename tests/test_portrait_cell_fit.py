import os
import unittest

import cv2
import numpy as np

import portrait_cell_fit as fit
from portrait_local_eigenmodes import assess


def surface():
    y, x = np.indices((512, 512))
    gray = 128+40*np.sin(.17*x+.08*y)+50*np.cos(.05*x-.2*y)
    return np.repeat(np.uint8(gray)[..., None], 3, axis=2)


class SensorTests(unittest.TestCase):
    def test_matching_observation_depends_on_exact_cell(self):
        a = np.full((512, 512, 3), 128, 'u1')
        b = a.copy()
        # Exactly the same 16x16 averages but incompatible at 8x8.
        b[0:8, 0:8] = 100
        b[8:16, 0:8] = 156
        self.assertEqual(assess(a, b), assess(a, b, cell=16))
        for cell in (8, 4):
            with self.assertRaisesRegex(ValueError, 'Different observations'):
                assess(a, b, cell=cell)
            self.assertEqual(assess(b, b, cell=cell), (0., 0.))
        for cell in (0, -8, 3, 4.0, True):
            with self.assertRaises(ValueError):
                assess(a, a, cell=cell)

    def test_different_quantization_must_not_require_matching_32px_replay(self):
        a = np.full((512, 512, 3), 128, 'u1')
        b = a.copy()
        # Quantization of four means followed by averaging is not associative.
        a[0:4, 0:8] += 1
        b[:8, :8] += 1
        assess(a, b, cell=8)
        b[:16, :16] = np.tile(b[:8, :8], (2, 2, 1))
        a[:16, :16] = np.tile(a[:8, :8], (2, 2, 1))
        a[:8, :8] = b[:8, :8] = 128
        assess(a, b, cell=8)
        with self.assertRaises(ValueError):
            assess(a, b)

    def test_library_must_be_absolute(self):
        with self.assertRaises(ValueError):
            fit.CellFit('local.dll')


@unittest.skipUnless(os.environ.get('PORTRAIT_CELL_FIT_DLL'), 'build cell_fit.cpp first')
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = fit.CellFit(os.environ['PORTRAIT_CELL_FIT_DLL'])

    def test_no_artificial_motion_on_constant_tone_difference(self):
        a = np.full((512, 512, 3), 96, 'u1')
        for n in (32, 64, 128):
            d, report = self.model.field(np.full((n, n, 3), 127, 'u1'), a)
            self.assertFalse(d.any())
            self.assertLess(report[1], report[0])

    def test_translation_and_determinism(self):
        draft = surface()
        for n in (32, 64, 128):
            camera = fit.BlockMeanCamera(512//n)
            y = np.roll(draft, (-1, 1), axis=(0, 1))
            raw = camera.forward(y)
            registered, report = self.model.register(raw, draft)
            old = np.mean((camera.forward(draft).astype('f')-raw)**2)
            new = np.mean((camera.forward(registered).astype('f')-raw)**2)
            self.assertLess(new, old*.4)
            self.assertLess(report['objective'][1], report['objective'][0])
            other, _ = self.model.register(raw, draft)
            np.testing.assert_array_equal(other, registered)

    def test_vector_bounds_for_adversarial_input(self):
        rng = np.random.default_rng(739)
        draft = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        for n in (32, 64, 128):
            raw = rng.integers(0, 256, (n, n, 3), dtype=np.uint8)
            d, _ = self.model.field(raw, draft[:, ::-1], .2)
            self.assertLessEqual(np.linalg.norm(d, axis=2).max(), .70001*512/n)
            for axis in (0, 1):
                self.assertLessEqual(np.linalg.norm(np.diff(d, axis=axis), axis=2).max(), .43001)

    def test_complete_registration_replays(self):
        draft = surface()
        orig = draft.copy()
        for n in (32, 64, 128):
            camera = fit.BlockMeanCamera(512//n)
            raw = camera.forward(draft)
            pics, _ = fit.render(raw, draft, [np.roll(draft, 1, 1), draft], self.model)
            self.assertEqual(len(pics), len(fit.NAMES))
            for pic in pics:
                np.testing.assert_array_equal(camera.forward(pic), raw)
        np.testing.assert_array_equal(draft, orig)

    def test_unsupported_calls(self):
        a, b = surface(), surface()[::8, ::8]
        for raw, draft, strength in ((a, a, 1.), (b, b, 2.), (b, a, np.nan),
                                     (b.astype('f'), a, 2.), (b, a, 0.)):
            with self.assertRaises(ValueError):
                self.model.field(raw, draft, strength)
        with self.assertRaisesRegex(ValueError, 'Guide'):
            fit.render(255-b, a, [a, a], self.model)
