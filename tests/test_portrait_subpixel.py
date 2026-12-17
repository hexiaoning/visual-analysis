import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_subpixel as model
import portrait_screen_subpixel as screen


class SubpixelTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(40).integers(30, 226, size=(32, 32, 3), dtype=np.uint8)

    def test_mirrored_draws_and_fields(self):
        for x in (self.x, self.x[:16, :16]):
            a = model.fields(x, 25)
            self.assertEqual(a.shape, (16, 8, len(x), len(x)))
            self.assertTrue(np.array_equal(a[:8, :5], a[8:, :5]))
            self.assertTrue(np.array_equal(a[:8, 5:], -a[8:, 5:]))
            self.assertTrue(np.array_equal(a, model.fields(x, 25)))
            self.assertFalse(np.array_equal(a, model.fields(x, 22)))
            gray = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32)
            low = (gray-127.)/56.
            for row, col in ((0, 0), (4, 8), (len(x)-1, 6)):
                area = low[max(row-1, 0):row+2, max(col-1, 0):col+2]
                self.assertAlmostEqual(a[0, 1, row, col], 3.*(low[row, col]-area.mean()), places=5)
            self.assertTrue((a[:, 4] == len(x)/8.-3.).all())
            self.assertTrue((np.diff(a[0, 2], axis=1) > 0).all())
            self.assertTrue((np.diff(a[0, 3], axis=0) > 0).all())

    @staticmethod
    def mock_net(x):
        return np.tile(x[:, 5:7], (1, 8, 1, 1))*.35

    def test_exact_replay_and_unprojected_cost(self):
        for x in (self.x, self.x[::2, ::2]):
            rows = list(model.render(x, self.mock_net, lambda y: cv2.add(y, (7, 7, 7, 0)), count=2))
            self.assertEqual(len({row[0] for row in rows}), 2)
            for _, template, pic, cost in rows:
                for a in (template, pic):
                    k = len(a)//len(x)
                    sums = a.astype(np.int32).reshape(len(x), k, len(x), k, 3).sum((1, 3))
                    self.assertTrue(np.array_equal((sums+k*k//2)//(k*k), x))
                self.assertGreater(cost, 1.)
            self.assertFalse(np.array_equal(rows[0][1], rows[1][1]))

    def test_dc_is_removed(self):
        def flat(x):
            return np.repeat(x[:, 6:7], 16, axis=1).round()
        guides = list(model.drafts(self.x, flat))
        self.assertEqual(len(guides), 16)
        self.assertTrue(all(np.array_equal(guides[0], z) for z in guides))

    def test_model_guard(self):
        for fn in (lambda x: x, lambda x: np.full((16, 16, 32, 32), np.nan)):
            with self.assertRaises(ValueError):
                next(model.drafts(self.x, fn))
        with self.assertRaises(ValueError):
            next(model.render(self.x, self.mock_net, lambda x: None))
        with self.assertRaises(ValueError):
            model.fields(self.x[:, :-1], 1)

    def test_gpu_failure_retries_the_same_fields(self):
        class Broken:
            def __call__(self, x):
                raise RuntimeError('device unavailable')

        with patch.object(screen.joint, 'runner', return_value=self.mock_net):
            runner = screen.Predictor('ignored', cpu=True)
        runner.gpu = Broken()
        fields = model.fields(self.x, 1)
        self.assertTrue(np.array_equal(runner(fields), self.mock_net(fields)))
        self.assertIsNone(runner.gpu)
        self.assertEqual(runner.devices, {'CPU'})

    def test_requires_landmarks_and_unique_keys(self):
        with self.assertRaises(ValueError):
            screen.expand(None, None, [], None, None, None)
        with self.assertRaises(ValueError):
            screen.expand(None, None, [(1, None, {})]*2, object(), None, None)
        self.assertEqual(screen.expand(None, None, [], object(), None, None), [])

    def test_proxy_match_does_not_override_raw_mismatch(self):
        raw = np.zeros((512, 512, 3), np.uint8)
        proposals = [(0, None, raw, 0.)]
        with (patch.object(model, 'render', return_value=proposals),
              patch.object(screen.shared, 'supported', return_value=False),
              patch.object(screen.light, 'register', return_value=raw)):
            self.assertEqual(screen.expand(raw, self.x, [(0, raw, {})], object(), None, None), [])

    def test_guard_suppresses_an_unsupported_burst_but_preserves_shared_texture(self):
        anchor = np.full((512, 512, 3), 117, np.uint8)
        y, x = np.indices((48, 48))
        patch = np.uint8(117+76*((x+y) % 2*2-1))[..., None]
        other = anchor.copy()
        other[220:268, 232:280] = patch
        self.assertTrue(np.array_equal(screen.guard(other, other.copy()), other))
        guarded = screen.guard(other, anchor)
        self.assertLess(guarded[226:262, 238:274].std(), 4.)
        self.assertTrue(np.array_equal(guarded[:128], other[:128]))
        self.assertEqual(guarded.dtype, np.uint8)

    def test_guard_leaves_a_constant_shift_intact(self):
        a = np.full((512, 512, 3), 126, np.uint8)
        self.assertTrue(np.array_equal(screen.guard(a, a+30), a))
