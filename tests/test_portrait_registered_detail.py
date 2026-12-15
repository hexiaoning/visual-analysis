import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_registered_detail as detail
import portrait_registered_refiner as refiner
import portrait_registered_train as trainer
import portrait_screen_generator as generator


def pattern():
    y, x = np.mgrid[:192, :192]
    return np.float32(122.+37.*np.cos(x*.091)+21.*np.sin(y*.13)+13.*np.cos((x+y)*.16))


class RegisteredDetailTests(unittest.TestCase):
    def test_registration_uses_observed_grid(self):
        src = pattern()
        for pitch in (8, 16, 32):
            size = 128//pitch
            target = cv2.resize(src[36:164, 26:154], (size, size), interpolation=cv2.INTER_AREA)
            w = np.full_like(target, 1./target.size)
            (cost, gain, out), initial = detail.register(src, target-target.mean(), w, pitch, (0., 0.))
            self.assertLess(cost, .1*initial)
            self.assertTrue(.52 <= gain <= 1.8)
            self.assertEqual(out.shape, (128, 128))
            # The coarse search provides an 8px-grid translation. A 4x4
            # observation alone may not identify contrast from a cold start.
            (cost, gain, _), initial = detail.register(src, target-target.mean(), w, pitch, (-8., 8.))
            self.assertLess(cost, .1*initial)
            self.assertTrue(.9 < gain < 1.1)
            (cost, gain, _), initial = detail.register(src, target-target.mean(), w, pitch, (-6., 4.))
            self.assertEqual(cost, initial)
            self.assertAlmostEqual(gain, 1., places=5)
        with self.assertRaises(ValueError):
            detail.register(src[:-1], target, w, 32, (0., 0.))

    def test_fit_cannot_invert_contrast(self):
        pic = pattern()
        weight = np.full_like(pic, 1./pic.size)
        cost, gain, _ = detail._fit(pic, pic.mean()-pic, weight)
        self.assertGreater(cost, 1.)
        self.assertAlmostEqual(float(gain), .52, places=5)

    def test_collect_train_only(self):
        names = [str(i)+'.png' for i in range(16)]
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t)
            path = folder/'data.zip'
            out = folder/'training.npy'
            with zipfile.ZipFile(path, 'w')as z:
                for k, name in enumerate(names):
                    pic = np.full((512, 512, 3), k, np.uint8)
                    z.writestr(name, cv2.imencode('.png', pic)[1].tobytes())
                z.writestr('unused.png', b'not a picture')
            with self.assertRaises(ValueError):
                trainer.collect(path, names+names, out)
            with self.assertRaises(ValueError):
                trainer.collect(path, names+['missing'], out)
            self.assertFalse(out.exists())
            trainer.collect(path, names, out)
            bank = detail.Bank(np.load(out, allow_pickle=False))
            self.assertEqual(bank.samples.shape, (16, 320, 320))
            np.testing.assert_array_equal(bank.samples[:, 5, 8], np.arange(16))
            with self.assertRaises(FileExistsError):
                trainer.collect(path, names, out)
            self.assertFalse(bank.modes(np.zeros((32, 32)), detail.REGIONS[0], 4))

    def test_recipes_avoid_reusing_a_face(self):
        options = [[(.1, k), (.2, k+1)]for k in range(3)]
        rows = list(detail._recipes(options, 6))
        self.assertGreater(len(rows), 1)
        for row in rows:
            self.assertEqual(len({choices[i][1]for i, choices in zip(row, options)}), 3)
        self.assertEqual(list(detail._recipes([[], [], []], 2)), [])
        self.assertEqual(list(detail._recipes([[options[0][0]]]*3, 2)), [])

    def test_registered_replay(self):
        rng = np.random.default_rng(173)
        bank = detail.Bank(rng.integers(0, 256, (16, 320, 320), dtype=np.uint8))
        base = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        source = base.copy()

        def modes(_, region, __):
            t, b, l, r = region
            texture = rng.normal(size=(b-t, r-l)).astype(np.float32)*20
            return [(.1, t, .2, texture, None)]

        with patch.object(bank, 'modes', modes):
            for scale in (16, 32):
                camera = joint.BlockMeanCamera(scale)
                raw = camera.forward(base)
                result = list(detail.render(raw, base, bank))
                self.assertEqual(len(result), 1)
                image, _, recipe = result[0]
                self.assertTrue(camera.contains(raw, image))
                self.assertFalse(np.array_equal(image, base))
                self.assertEqual(len(recipe), 3)
                with self.assertRaises(ValueError):
                    list(detail.render(raw+1, base, bank))
                refined = list(refiner.project(raw, [image], [recipe], base, lambda x: x))
                self.assertEqual(len(refined), 1)
                self.assertTrue(camera.contains(raw, refined[0][1]))
            np.testing.assert_array_equal(base, source)

    def test_diversity_and_budget(self):
        rng = np.random.default_rng(11)
        pics = list(rng.integers(0, 256, (3, 512, 512, 3), dtype=np.uint8))
        result = refiner.choose([*pics, pics[0]], [.1, .2, .25, .5], 4)
        self.assertEqual(sorted(result), [0, 1, 2])
        self.assertEqual(refiner.choose(pics, [.1, .2, .25], 1), [0])
        with self.assertRaises(ValueError):
            refiner.choose(pics, [np.inf]*3, 1)
        with self.assertRaises(ValueError):
            generator.analyze(None, None, None, None, registered_bank=True)
        with self.assertRaises(ValueError):
            refiner.expand(None, [(0, None, {})]*2, None, True, None)

    def test_unconfirmed_detail_never_displayed(self):
        pic = np.zeros((512, 512, 3), np.uint8)
        rows = [(pic, [(1, .25, .2)])]
        with (patch.object(refiner.light, 'conditions', return_value=[pic]),
              patch.object(detail, 'drafts', return_value=rows),
              patch.object(refiner.shared, 'measure', return_value={}),
              patch.object(refiner.shared, 'supported', return_value=False)):
            self.assertEqual(refiner.expand(pic, [(0, pic, {})], True, True, lambda x: x), [])


if __name__ == '__main__':
    unittest.main()
