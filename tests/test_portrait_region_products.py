import unittest
from unittest.mock import patch

import numpy as np

import portrait_joint_heads as joint
import portrait_region_products as products
import portrait_screen_generator as generator
import portrait_screen_products as screen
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


class RegionProductTests(unittest.TestCase):
    def test_cover_binary_product(self):
        cost = np.tile(1.-np.eye(2), (3, 1, 1))
        recipes = products.plan(cost, 2, 12)
        self.assertEqual(len(recipes), 6)
        total = [(0, 0, 0), (1, 1, 1), *recipes]
        self.assertEqual(len(set(total)), 8)
        self.assertEqual(products.plan(cost, 2, 2), recipes[:2])
        self.assertEqual(products.plan(cost*0, 1, 6), [])
        self.assertEqual(products.plan(cost, 2, 2, seeds=total[:2]), recipes[:2])

    def test_limits(self):
        for cost in [np.zeros((2, 3, 3)), np.zeros((3, 19, 19)),
                     np.full((3, 2, 2), np.inf), -np.ones((3, 2, 2))]:
            with self.assertRaises(ValueError):
                products.plan(cost, 1, 2)
        for fixed, count in [(0, 1), (3, 1), (1, 13), (1, 0)]:
            with self.assertRaises(ValueError):
                products.plan(np.zeros((3, 2, 2)), fixed, count)

    def test_bounded_expression(self):
        state = stats.measurements(face())
        for initial in (0., 2., 19., 44.):
            state[[0, 4]] = initial
            up, down = products._changes(state)
            self.assertLessEqual(up[0], max(0., 20.-initial))
            self.assertLessEqual(up[4], max(0., 43.-initial))
            for delta in (up, down):
                self.assertLessEqual(abs(delta[0]), initial*.42)
                self.assertLessEqual(abs(delta[4]), initial*.48)

    def test_render_and_replay(self):
        pic = np.random.default_rng(2).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        src = pic.copy()
        masks = products._masks()
        self.assertTrue(np.all(masks >= 0.))
        self.assertTrue(np.all(masks.sum(0) <= 1.00001))
        previews = list(products.render([pic], [face()], count=2))
        self.assertEqual(len(previews), 2)
        for recipe, image, error in previews:
            self.assertIsNone(error)
            self.assertEqual(recipe[0], recipe[2])
            self.assertNotEqual(recipe[0], recipe[1])
            np.testing.assert_array_equal(pic[:150], image[:150])
            self.assertFalse(np.array_equal(pic, image))
        for scale in [16, 32]:
            camera = joint.BlockMeanCamera(scale)
            raw = camera.forward(pic)
            result = list(products.render([pic], [face()], raw=raw, count=2))
            self.assertEqual(len(result), 2)
            for recipe, image, error in result:
                self.assertTrue(camera.contains(raw, image))
                self.assertGreater(error, 0.)
            with self.assertRaises(ValueError):
                list(products.render([pic], [face()], raw=raw+1))
        np.testing.assert_array_equal(pic, src)

    def test_invalid_and_missing_landmarks(self):
        pic = np.zeros((512, 512, 3), np.uint8)
        self.assertEqual(list(products.render([pic], [face()*0])), [])
        for pics, pts in [([], []), ([pic], []), ([pic[:10]], [face()]), ([pic]*7, [face()]*7)]:
            with self.assertRaises(ValueError):
                list(products.render(pics, pts))
        with self.assertRaises(ValueError):
            generator.analyze(None, None, None, None, region_products=True)
        with self.assertRaises(ValueError):
            screen.expand(pic, [(0, pic, {})]*2, True)

    def test_screen_guard_and_conflicts(self):
        pic = np.zeros((512, 512, 3), np.uint8)
        anchors = [(1, pic, {}), (2, pic, {})]
        def measure(_, img):
            value = [.95, .82, .99, .96, .94][img[0, 0, 0]]
            return dict(mean=value, min=value, correlation=value)

        def compare(a, b):
            return b < 300 and (a, b) != (301, 2)

        with (patch.object(stats, 'locate', return_value=face()),
              patch.object(products, 'render', return_value=[((), pic+j, None) for j in range(1, 5)]),
              patch.object(screen.shared, 'measure', measure),
              patch.object(screen.shared, 'supported', return_value=True),
              patch.object(screen.atlas, 'repeated_change', return_value=True),
              patch.object(screen.atlas.motion, 'signatures'),
              patch.object(screen.atlas.patterns, 'supplement', return_value=compare)):
            result = screen.expand(pic, anchors, True)
        self.assertEqual([k for k, _, _ in result], [302])


if __name__ == '__main__':
    unittest.main()
