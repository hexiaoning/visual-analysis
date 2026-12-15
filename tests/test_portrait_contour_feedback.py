import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import portrait_contour_feedback as feedback
import portrait_contour_model as model
import portrait_contour_train as trainer
import portrait_joint_heads as joint
import portrait_screen_contours as screen
import portrait_screen_generator as generator
import portrait_shape_statistics as stats


def face():
    p = np.full((98, 2), 256., np.float32)
    for j, x in enumerate((192., 320.)):
        p[33+j*9:42+j*9] = [x, 195.]
        p[60+j*8:68+j*8] = [x, 230.]
        p[61+j*8:64+j*8, 1] -= 8.
        p[65+j*8:68+j*8, 1] += 8.
    p[54:60] = [256., 292.]
    p[55, 0], p[59, 0] = 226., 286.
    p[76:96, 1] = 355.
    p[76, 0], p[82, 0] = 200., 312.
    p[93:96, 1] += 12.
    return p


def samples():
    rng = np.random.default_rng(81)
    for index in range(40):
        p = face()
        p[33:51, 1] += index % 6
        p[59, 0] += index % 5
        p[82, 0] += index % 4
        yield p, *(rng.integers(0, 256, (w, w, 3), dtype=np.uint8) for w in [16, 32])


class ContourTests(unittest.TestCase):
    def test_train_then_load(self):
        rows = list(samples())
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            path = folder/'landmarks'
            path.write_bytes(b'hr')
            self.assertEqual(trainer.train(rows, folder, path), (32, 8))
            for size, j in [(16, 1), (32, 2)]:
                filename = folder/f'contour-{size}.npz'
                fitted = model.load(filename, size, path)
                for i in range(8):
                    p, small, large = rows[32+i]
                    prediction = model.forecast((None, small, large)[j], fitted)
                    np.testing.assert_allclose(prediction+fitted['residuals'][i], p[33:96], atol=1.e-6)
                with self.assertRaises(ValueError):
                    model.forecast(rows[0][3-j], fitted)
                with self.assertRaises(ValueError):
                    model.load(filename, 48-size, path)
            path.write_bytes(b'other')
            with self.assertRaises(ValueError):
                model.load(filename, size, path)
            with self.assertRaises(FileExistsError):
                trainer.train(rows, folder, path)

    def test_joint_order_and_calibration(self):
        rows = list(samples())
        pts, low, high = zip(*rows)
        with self.assertRaises(ValueError):
            model.fit([*low[:-1], high[0]], pts, 32)
        with self.assertRaises(ValueError):
            model.fit(low, pts, 33)
        np.testing.assert_array_equal(np.concatenate(model.PARTS)[model.ORDER], np.arange(33, 96))
        fitted = model.fit(low, pts, 32)
        first = feedback.targets(low[0], pts[0], fitted, 5)
        self.assertTrue(1 <= len(first) <= 5)
        np.testing.assert_allclose(first, feedback.targets(low[0], pts[0], fitted, 5))
        with self.assertRaises(ValueError):
            feedback.targets(low[0], pts[0], fitted, 13)

    def test_feedback_measured_after_projection(self):
        image = np.random.default_rng(42).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        original = image.copy()
        goal = face()
        goal[33:51, 1] -= 7.
        for scale in (16, 32):
            camera = joint.BlockMeanCamera(scale)
            raw = camera.forward(image)
            for good in (True, False):
                seen = []
                def measure(pic, _):
                    self.assertTrue(camera.contains(raw, pic))
                    seen.append(pic)
                    return goal if good and len(seen) == 2 else face()

                with (patch.object(feedback, 'targets', return_value=[goal]),
                      patch.object(stats, 'locate', measure)):
                    rows = list(feedback.render(raw, image, face(), None, None))
                self.assertEqual(len(rows), 1)
                output, landmarks, cost, log = rows[0]
                self.assertTrue(log['retry'])
                self.assertEqual(len(seen), 2)
                self.assertIs(output, seen[int(good)])
                self.assertEqual(log['after'] < log['before'], good)
                self.assertGreater(cost, 0.)
                np.testing.assert_array_equal(landmarks, goal if good else face())
            with self.assertRaises(ValueError):
                list(feedback.render(raw+1, image, face(), None, None))
        np.testing.assert_array_equal(image, original)

    def test_zero_motion_and_anchor_direction(self):
        pic = np.random.default_rng(1).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        basis = feedback._basis(face())
        np.testing.assert_array_equal(feedback._warp(pic, basis, np.zeros((63, 2))), pic)
        prior = face()[33:96].copy()
        prior[:18, 1] -= 10.
        with patch.object(model, 'forecast', return_value=prior):
            goals = feedback.targets(None, face(), dict(residuals=np.zeros((8, 63, 2))), 5)
        self.assertEqual(len(goals), 2)
        self.assertLess(goals[0][33, 1], face()[33, 1])
        self.assertGreater(goals[1][33, 1], face()[33, 1])

    def test_bounded_search_restarts_from_original(self):
        pic = np.zeros((512, 512, 3), np.uint8)
        pts = face()
        target = pts+1.
        gains = []

        def deform(image, basis, step):
            self.assertIs(image, pic)
            gains.append(round(float(step[0, 0]), 2))
            return image+len(gains)

        def score(_, image):
            s = [.96, .86, .92, .90, .94][image[0, 0, 0]]
            return dict(mean=s, correlation=s)

        with (patch.object(feedback, 'targets', return_value=[target]),
              patch.object(feedback, '_warp', deform),
              patch.object(screen.shared, 'supported', return_value=True),
              patch.object(screen.shared, 'measure', score)):
            result = list(screen.bounded(pic, None, pic, pts, None, score(None, pic)))
        self.assertEqual([1., .7], gains)
        self.assertEqual(result[0][0], 410)
        self.assertEqual(result[0][1][0, 0, 0], 2)

    def test_failed_support_never_relaxes(self):
        pic = np.zeros((512, 512, 3), np.uint8)
        with (patch.object(feedback, 'targets', return_value=[face()]),
              patch.object(feedback, '_warp', return_value=pic),
              patch.object(screen.shared, 'supported', return_value=True),
              patch.object(screen.shared, 'measure', return_value=dict(mean=.95, correlation=.85))):
            base = dict(mean=.95, correlation=.95)
            self.assertEqual(list(screen.bounded(pic, None, pic, face(), None, base)), [])

    def test_screen_guards(self):
        pic = np.zeros((512, 512, 3), np.uint8)
        with self.assertRaises(ValueError):
            generator.analyze(pic, None, None, None, contour_model={})
        with self.assertRaises(ValueError):
            screen.expand(pic, None, [(0, pic, {})]*2, True, {})
        with patch.object(stats, 'locate', return_value=face()*0):
            self.assertEqual(screen.expand(pic, None, [(0, pic, {})], True, {}), [])

        def render(*args, **kwargs):
            self.assertFalse(kwargs['exact'])
            for i in range(4):
                yield pic+i+1, face(), 0., dict(target=i)

        def measure(_, image):
            value = [.96, .89, .98, .94, .93][image[0, 0, 0]]
            return dict(mean=value, min=value, correlation=value)

        def distinct(i, j):
            return j < 400 and (i, j) != (401, 1)

        with (patch.object(stats, 'locate', return_value=face()),
              patch.object(feedback, 'render', render),
              patch.object(screen.shared, 'measure', measure),
              patch.object(screen.shared, 'supported', return_value=True),
              patch.object(screen.atlas, 'repeated_change', return_value=True),
              patch.object(screen.atlas.motion, 'signatures'),
              patch.object(screen.atlas.patterns, 'supplement', return_value=distinct)):
            result = screen.expand(pic, None, [(0, pic, {}), (1, pic, {})], True, {})
        self.assertEqual([k for k, _, _ in result], [402])


if __name__ == '__main__':
    unittest.main()
