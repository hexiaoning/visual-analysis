import unittest
import numpy as np

import portrait_conditional_light as light


class ConditionalLightTests(unittest.TestCase):
    def test_projection_is_signed_and_exact(self):
        rng = np.random.default_rng(684)
        raw = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        center = 255-raw
        shift = light.field(raw, center)
        for shadow in (False, True):
            offsets = []
            for v in (0, 255):
                draft = np.full((512, 512, 3), v, np.uint8)
                face, preview, actual = light.refine(raw, center, shift, draft, shadow)
                self.assertEqual(face.shape, preview.shape)
                sums = face.reshape(64, 8, 64, 8, 3).sum((1, 3), dtype=np.int32)
                np.testing.assert_array_equal((sums+32)//64-actual, raw)
                offsets.append(actual)
            np.testing.assert_array_equal(*offsets)

    def test_constant_training_data_does_not_invent_variation(self):
        pic = np.full((512, 512, 3), 128, np.uint8)
        mean, cov = light.fit([pic, pic])
        guides = dict(light.scene(pic[:64, :64], mean, cov))
        np.testing.assert_array_equal(guides['dark'], guides['light'])
        with self.assertRaises(ValueError):
            next(light.scene(pic, mean, cov))
        with self.assertRaises(ValueError):
            light.fit([pic])
        cov[0, 0] = np.nan
        with self.assertRaises(ValueError):
            next(light.scene(pic[:64, :64], mean, cov))

    def test_reject_weak_direct_replay_and_unstable_pairs(self):
        rows = dict(tone1=dict(eligible=False, rawcorr=.99),
                    tone0=dict(eligible=True, rawcorr=.98),
                    dark=dict(eligible=True, rawcorr=.94),
                    light=dict(eligible=True, rawcorr=.89))
        self.assertEqual(light.choose(rows, rows, lambda i, j: None, True), (['dark'], None))
        self.assertEqual(light.choose(rows, rows, lambda i, j: None), (['tone0'], None))
        self.assertEqual(light.choose(rows, rows, lambda i, j: 'eyes'), (['tone0', 'dark'], 'eyes'))
        self.assertEqual(light.choose(['light'], rows, lambda i, j: 'mouth'), ([], None))


if __name__ == '__main__':
    unittest.main()
