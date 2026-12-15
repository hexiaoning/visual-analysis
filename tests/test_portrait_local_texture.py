import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import zipfile

import cv2
import numpy as np

import portrait_local_texture as texture
import portrait_screen_generator as generator
import portrait_screen_texture as screen
import portrait_texture_train as training


class TextureTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(10)
        self.image = cv2.resize(rng.integers(60, 190, (20, 20, 3), np.uint8), (512, 512),
                                interpolation=cv2.INTER_CUBIC)
        self.image[230:237, 170:222] = 30
        self.image[230:237, 290:342] = 30
        self.image[354:368, 210:286] = 230
        self.bank = texture.TextureBank(np.stack([
            training.crop(np.roll(self.image, j % 11-5, axis=0)) for j in range(16)]))

    def test_input_contract(self):
        with self.assertRaises(ValueError):
            training.crop(None)
        with self.assertRaises(ValueError):
            texture.TextureBank(np.zeros((15, 160, 160), np.uint8))
        with self.assertRaises(ValueError):
            texture.TextureBank(np.zeros((16, 160, 160), np.float32))
        with self.assertRaises(ValueError):
            training.collect(None, ['one']*16, None)
        with self.assertRaises(ValueError):
            generator.analyze(None, None, None, None, texture_bank=self.bank)

    def test_archive_reads_only_training_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp)/'data.zip'
            names = [str(i) for i in range(16)]
            data = cv2.imencode('.png', self.image)[1].tobytes()
            with zipfile.ZipFile(archive, 'w') as z:
                for name in names:
                    z.writestr(name, data)
                z.writestr('test', b'not an image')
            result = Path(tmp)/'crops.npy'
            training.collect(archive, names, result)
            bank = texture.TextureBank(np.load(result, mmap_mode='r', allow_pickle=False))
            np.testing.assert_array_equal(bank.samples[0], training.crop(self.image))
            self.assertEqual(len(bank.samples), 16)
            del bank
            with self.assertRaises(FileExistsError):
                training.collect(archive, names, result)

    def test_uninformative_observation(self):
        raw = np.full((32, 32, 3), 143, np.uint8)
        center = np.full_like(self.image, 143)
        self.assertEqual(list(texture.generate(raw, center, self.bank, None)), [])
        with self.assertRaises(ValueError):
            list(texture.generate(raw, self.image, self.bank, None))
        with self.assertRaises(ValueError):
            list(texture.drafts(raw, center, self.bank, count=0))

    def test_conditioned_patches_deterministic(self):
        raw = cv2.resize(self.image, (32, 32), interpolation=cv2.INTER_AREA)
        a = list(texture.drafts(raw, self.image, self.bank))
        b = list(texture.drafts(raw, self.image, self.bank))
        self.assertEqual(len(a), 4)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(any(np.any(p != self.image) for p in a))
        for p in a:
            np.testing.assert_array_equal(p[:160], self.image[:160])
            np.testing.assert_array_equal(p[:, :128], self.image[:, :128])

    def test_two_cameras_and_decoder(self):
        for scale in (16, 32):
            camera = texture.joint.BlockMeanCamera(scale)
            raw = camera.forward(self.image)
            count = []

            def restore(guide):
                count.append(guide.shape)
                return guide

            results = list(texture.generate(raw, self.image, self.bank, restore, count=2))
            self.assertTrue(results)
            self.assertEqual(count, [self.image.shape]*len(results))
            for p, e in results:
                self.assertTrue(np.isfinite(e))
                self.assertTrue(camera.contains(raw, p))
            with self.assertRaises(ValueError):
                list(texture.generate(raw, self.image, self.bank, lambda p: raw))

    def test_balanced_choice_does_not_waste_a_slot_on_a_duplicate(self):
        signatures = np.float32([[1., 0.], [1., 0.], [-1., 0.], [0., 1.]])
        order = texture._choose(signatures, np.array([0., 0., .01, .02]), 3)
        self.assertIn(2, order)
        self.assertIn(3, order)

    def test_combination_keeps_existing_and_checks_every_shape(self):
        image = self.image
        rows = [(10, image, {})]
        metrics = dict(mean=.93, min=.87, correlation=.90)
        variants = [(image, None, None), (image, None, None)]
        with (patch.object(texture, 'generate', return_value=[(image, 1.)]),
              patch.object(screen.shared, '_guidance', return_value=(image, None)),
              patch.object(screen.light, 'register', return_value=image),
              patch.object(screen.light, 'present', return_value=image),
              patch.object(screen.shared, 'measure', return_value=metrics),
              patch.object(screen.shared, 'supported', side_effect=[True, False, True]),
              patch.object(screen.stats, 'locate', return_value='points'),
              patch.object(screen.stats, 'frame'),
              patch.object(screen.shapes, 'variants', return_value=variants),
              patch.object(screen.atlas, 'select', return_value=[]) as select):
            result = screen.expand(image, None, rows, True, self.bank, image, 1., None, shape_model={})
        self.assertEqual(result, [])
        pictures, fixed, options, _, _, points = select.call_args.args
        self.assertEqual(fixed, (10,))
        self.assertEqual(set(pictures), {10, 200, 211})
        self.assertEqual(set(options), {200, 211})
        self.assertEqual(points, {200: 'points'})

    def test_replay_support_precedes_display(self):
        image = self.image
        existing = [(0, image, {})]
        raw = cv2.resize(image, (32, 32))
        with (patch.object(texture, 'generate', return_value=[(image, 3.), (image, 1.)]),
              patch.object(screen.shared, '_guidance', return_value=(image, None)),
              patch.object(screen.light, 'register', return_value=image) as register,
              patch.object(screen.light, 'present', return_value=image),
              patch.object(screen.shared, 'measure', return_value={}),
              patch.object(screen.shared, 'supported', return_value=False)):
            self.assertEqual(screen.expand(image, raw, existing, True, self.bank, image, 1., None), [])
            self.assertEqual(register.call_count, 1)
        with self.assertRaises(ValueError):
            screen.expand(image, raw, existing, True, self.bank, image, float('nan'), None)


if __name__ == '__main__':
    unittest.main()
