import io
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_appearance_screen as screen
import portrait_innovation as inn
import portrait_innovation_train as training
import portrait_motion_candidates as entry
from portrait_preimage import BlockMeanCamera


def head(_):
    return np.zeros((1, 4, 16, 32, 32), np.float32)


def model():
    weights = np.zeros((212, 16), np.float32)
    weights[105, :8] = 1.5
    mean = np.zeros((19, 20, 3), np.float32)
    modes = np.random.default_rng(22).normal(0., .05, (16, 19, 20, 3)).astype('f')
    return weights, mean, modes


class InnovationTests(unittest.TestCase):
    def test_pair_uses_only_quantized_observation(self):
        seen = []

        def run(x):
            seen.append(x)
            return head(x)

        pic = np.full((512, 512, 3), 100, np.uint8)
        other = pic.copy()
        other[:8] += 22
        other[8:16] -= 22
        low, truth = training.paired(pic, run)
        low2, truth2 = training.paired(other, run)
        np.testing.assert_array_equal(low, low2)
        np.testing.assert_array_equal(seen[0], seen[1])
        self.assertFalse(np.array_equal(truth, truth2))

    def test_train_split(self):
        names = [str(i) for i in range(64)]
        for train, test in [(names, ['4']), (names[:14], []), (names+['1'], [])]:
            with self.assertRaises(ValueError):
                training.train(None, dict(train=train, test=test), None, None)

    def test_transform_phase(self):
        x = np.arange(128*128).reshape(128, 128)
        np.testing.assert_array_equal(inn._cells(x)[9, 16], x[36:40, 64:68].ravel())
        features, contrast = inn._features(x)
        self.assertEqual(features.shape, (32, 32, 53))
        self.assertEqual(contrast.shape, (32, 32, 1))
        self.assertTrue(np.all(contrast >= 8.))

    def test_paired_learning_and_reload(self):
        rng = np.random.default_rng(123)
        originals = rng.integers(0, 256, (64, 128, 128), dtype=np.uint8)
        inputs = np.stack([cv2.GaussianBlur(p, (3, 3), .9) for p in originals])
        w, mu, v = inn.fit(inputs, originals)
        buf = io.BytesIO()
        np.savez(buf, weights=w, mean=mu, modes=v, version=1)
        buf.seek(0)
        restored = inn.load(buf)
        self.assertEqual(restored[2].shape, (16, 19, 20, 3))
        self.assertTrue(np.linalg.norm(restored[0]) > 0.)
        self.assertEqual(len(list(inn.fields(mu, v))), 9)
        self.assertGreater(np.linalg.norm(v), .01)

    def test_reject_invalid_training_and_weights(self):
        bad = np.zeros((64, 128, 128), np.uint8)
        for x in [bad[:1], bad[:, :, :-1], bad.astype('f'), bad]:
            with self.assertRaises(ValueError):
                inn.fit(x, x)
        w, mu, v = model()
        for coeff, version in [(w, 2), (w[:-1], 1), (w+np.nan, 1), (w+25., 1)]:
            data = io.BytesIO()
            np.savez(data, version=version, weights=coeff, mean=mu, modes=v)
            data.seek(0)
            with self.assertRaises(ValueError):
                inn.load(data)

    def test_single_input_exact_guides(self):
        for n in [16, 32]:
            raw = np.full((n, n, 3), 89, np.uint8)
            original = raw.copy()
            guides = list(inn.guides(raw, head, model()))
            self.assertEqual(len(set(a.tobytes() for a in guides)), 9)
            for x in guides:
                self.assertTrue(BlockMeanCamera(128//n).contains(raw, x))
            np.testing.assert_array_equal(raw, original)

    def test_new_encodings_and_error_before_projection(self):
        raw = np.full((32, 32, 3), 88, np.uint8)
        encoded = []

        def encode(pic):
            encoded.append(pic.tobytes())
            return (pic,)

        def decode(features):
            return np.full_like(features[0], 91)

        output = list(inn.render(raw, head, model(), encode, decode))
        self.assertEqual(len(set(encoded)), 9)
        for pic, cost in output:
            self.assertTrue(BlockMeanCamera(16).contains(raw, pic))
            self.assertEqual(cost, 3.)

    def test_block_screening_respects_replay_and_duplicates(self):
        raw = np.full((32, 32, 3), 88, np.uint8)
        pic = np.full((512, 512, 3), 88, np.uint8)
        old = [(2, pic, 1.)]
        chosen = entry.add_innovations(raw, old, 1., [(pic, 1.), (pic, 2.)])
        self.assertEqual([r[0] for r in chosen], [2])
        for x, e in [(pic+5, .3), (pic, np.nan), (pic, -1.)]:
            with self.assertRaises(ValueError):
                entry.add_innovations(raw, old, 1., [(x, e)])

    def test_preview_duplicates_do_not_block_an_alternative(self):
        photo = np.full((512, 512, 3), 88, np.uint8)
        proxy = np.full((32, 32, 3), 88, np.uint8)
        scores = dict(correlation=.92, min=.93)
        rows = [(i, photo+k, scores) for i, k in enumerate([0, 1, 6, 11, 16])]
        with patch.object(screen.atlas, 'difference_test', return_value=lambda a, b: True):
            result = screen._add_innovations(photo, proxy, photo, scores, 1., rows,
                                             [], None, None, compete=True)
        self.assertEqual([i for i, _, _ in result], [0, 2, 3, 4])

    def test_incompatible_options(self):
        with self.assertRaisesRegex(ValueError, 'anatomy'):
            entry.predict(None, None, None, None, innovation=model())
        with self.assertRaisesRegex(ValueError, 'anatomy'):
            screen.predict(None, None, None, None, None, innovation=model())


if __name__ == '__main__':
    unittest.main()
