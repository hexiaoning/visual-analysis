import unittest
from unittest.mock import patch

import numpy as np

import portrait_crossed_motion as cross
import portrait_motion_candidates as entry


class CrossedMotionTests(unittest.TestCase):
    def test_needs_two_regions_and_no_repeated_parent(self):
        zero = np.zeros((3, 4))
        one = np.ones_like(zero)
        probes = {(1, 5): one, (1, 6): -one, (2, 6): .75*one,
                  (3, 7): np.array([[90.], [0.], [0.]])*one}
        self.assertEqual(cross.plan([zero], probes), [(1, 5), (2, 6)])
        self.assertEqual(cross.plan([zero], {(1, 5): zero}), [])
        with self.assertRaises(ValueError):
            cross.plan([zero], probes, count=4)

    def test_replay_and_invalid_parents(self):
        rng = np.random.default_rng(5627)
        center = np.full((512, 512, 3), 128, np.uint8)
        field = np.zeros((512, 512, 2), np.float32)
        field[175:400, :, 0] = 3.
        for side in (16, 32):
            raw = np.full((side, side, 3), 128, np.uint8)
            camera = cross.joint.BlockMeanCamera(512//side)
            texture = camera.project_smooth(raw, rng.integers(50, 200, center.shape, dtype=np.uint8))
            pool = [(center, 0.)]*4 + [(texture, 1.)]*4
            with patch.object(cross.paired, 'fields', return_value=[field]):
                outputs = list(cross.render(raw, center, 5., pool, None))
                self.assertEqual(len(outputs), 1)
                pic, error, recipe = outputs[0]
                self.assertEqual(recipe, (1, 5))
                self.assertTrue(camera.contains(raw, pic))
                self.assertFalse(np.array_equal(pic, texture))
                self.assertLessEqual(error**2, 50.)
                self.assertEqual(list(cross.render(raw, center, .2, pool, None)), [])
                for bad in [(texture, np.nan), (center*0, 0.)]:
                    with self.assertRaises(ValueError):
                        list(cross.render(raw, center, 5., [bad]+pool[1:], None))

    def test_crossed_preserves_selection_and_checks_duplicates(self):
        pic = np.zeros((512, 512, 3), np.uint8)
        pool = [(pic, 0.)]*4
        extra = [(pic, 0., (1, 5)), (pic, 0., (2, 6))]
        with (patch.object(entry.texture, 'render', return_value=pool),
              patch.object(entry.paired, 'render', return_value=pool),
              patch.object(entry.cross, 'render', return_value=extra),
              patch.object(entry.patterns, 'supplement', return_value=lambda a, b: a == 10)):
            output = entry._generate(None, pic, 1., None, None, None, 'crossed', False)
            self.assertEqual([j for j, _, _ in output], [0, 10])
