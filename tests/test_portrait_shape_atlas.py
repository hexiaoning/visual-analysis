import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_screen_atlas as screen
import portrait_screen_generator as generator
import portrait_shape_atlas as atlas
import portrait_shape_statistics as stats
import portrait_shape_train as train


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


class ShapeModelTests(unittest.TestCase):
    def test_scale_rotation_translation(self):
        p = face()
        expected = [16., 35., 60., 112., 12., 6.]
        np.testing.assert_allclose(stats.measurements(p), expected)
        transform = cv2.getRotationMatrix2D((256., 256.), 16., .88)
        rotated = cv2.transform(p[None], transform)[0]
        np.testing.assert_allclose(stats.measurements(rotated), expected, atol=1.e-4)
        with self.assertRaises(ValueError):
            stats.frame(np.zeros_like(p))

    def test_reject_bad_network_outputs(self):
        image = np.zeros((512, 512, 3), np.uint8)
        for result in [np.zeros((98, 2)), np.full((1, 98, 2), np.nan)]:
            with self.assertRaises(ValueError):
                stats.locate(image, lambda _: result)

    def test_train_and_reload(self):
        rng = np.random.default_rng(7)
        samples = []
        for i in range(40):
            points = face()
            points[59, 0] += i % 6
            samples.append((points, rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)))
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t)
            landmark = folder/'landmark'
            landmark.write_bytes(b'test')
            self.assertEqual(train.fit_and_write(iter(samples), folder, landmark), (32, 8))
            for side in [16, 32]:
                path = folder/f'shape-{side}.npz'
                model = stats.load(path, side, landmark)
                self.assertEqual(len(model['ref']), 32)
                cloud = stats.distribution(np.zeros((side, side, 3), np.uint8), model)
                self.assertEqual(cloud.shape, (8, 6))
                self.assertTrue(np.all(cloud >= model['limits'][0]))
                self.assertTrue(np.all(cloud <= model['limits'][1]))
                with self.assertRaises(ValueError):
                    stats.load(path, 48-side, landmark)
            with self.assertRaises(FileExistsError):
                train.fit_and_write(samples, folder, landmark)
            landmark.write_bytes(b'other')
            with self.assertRaises(ValueError):
                stats.load(path, 32, landmark)

    def test_no_overlap_or_mixed_sizes(self):
        small = np.zeros((16, 16, 3), np.uint8)
        with self.assertRaises(ValueError):
            stats.fit([small]*24, [face()]*24, 17)
        with self.assertRaises(ValueError):
            stats.fit([small]*23+[np.zeros((32, 32, 3), np.uint8)], [face()]*24, 16)

    def test_joint_limits_and_spacing(self):
        base = stats.measurements(face())
        self.assertEqual(atlas.plans(base, base[None]), [])
        base[[0, 4]] = 0.
        cloud = base+np.random.default_rng(4).normal(size=(32, 6))*10.
        values = atlas.plans(base, cloud)
        self.assertGreater(len(values), 1)
        for j, delta in enumerate(values):
            self.assertEqual(delta[0], 0.)
            self.assertEqual(delta[4], 0.)
            for other in values[:j]:
                self.assertGreaterEqual(np.linalg.norm((other-delta)/atlas.SCALES), 1.55)

    def test_exact_round_trip_and_untouched_input(self):
        image = np.random.default_rng(92).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        copy = image.copy()
        p = face()
        values = stats.measurements(p)+np.array([[2., 4., 6., 11., 5., 6.]])
        for side in [16, 32]:
            camera = joint.BlockMeanCamera(512//side)
            raw = camera.forward(image)
            with patch.object(stats, 'distribution', return_value=values):
                result = list(atlas.variants(raw, image, p, {}))
                self.assertTrue(result)
                for photo, _, error in result:
                    self.assertTrue(camera.contains(raw, photo))
                    self.assertFalse(np.array_equal(photo, image))
                    self.assertGreater(error, 0.)
                with self.assertRaises(ValueError):
                    list(atlas.variants(255-raw, image, p, {}))
        np.testing.assert_array_equal(image, copy)

    def test_reject_unverified_options(self):
        for kwargs in [dict(shape_model={}), dict(shape_model={}, landmarks=True, residuals={})]:
            with self.assertRaises(ValueError):
                generator.analyze(None, None, None, None, **kwargs)
        self.assertEqual(screen.explore(None, None, [], True, {}), [])
        with self.assertRaises(ValueError):
            screen.explore(None, None, [(1, None, {}), (1, None, {})], True, {})

    def test_require_repeated_anatomical_changes(self):
        first = np.zeros((2, 6))
        second = np.array([[0., 19., 0., 11., 9., 7.]]*2)
        self.assertFalse(screen.repeated_change(first, second))
        second[:, 0] = [4., -4.]
        self.assertFalse(screen.repeated_change(first, second))
        second[:, 0] = [4., 4.]
        self.assertTrue(screen.repeated_change(first, second))
        second[:, 0] = 0.
        second[:, 2] = 12.
        second[:, 3:] = 0.
        self.assertTrue(screen.repeated_change(first, second))
        self.assertFalse(screen.repeated_change(None, second))

    def test_screen_filters_against_every_anchor_and_peer(self):
        raw = np.zeros((512, 512, 3), np.uint8)
        anchors = [(0, raw, {}), (2, raw, {})]
        def render(*args, **kwargs):
            for i in range(5):
                yield raw+i, None, 0.

        def compare(a, b):
            return a//10 == 11 and (b != 2 or a != 110) and b < 100

        def measure(_, y):
            val = .96 if y is raw else [.98, .1, .92, .94, .97][y[0, 0, 0]]
            return dict(mean=val, min=val, correlation=val)

        with (patch.object(stats, 'locate', return_value=face()),
              patch.object(atlas, 'variants', render),
              patch.object(screen, 'repeated_change', return_value=True),
              patch.object(screen.shared, 'measure', measure),
              patch.object(screen.shared, 'supported', return_value=True),
              patch.object(screen.motion, 'signatures'),
              patch.object(screen.patterns, 'supplement', return_value=compare)):
            result = screen.explore(raw, None, anchors, True, {})
        self.assertEqual([k for k, _, _ in result], [114])


if __name__ == '__main__':
    unittest.main()
