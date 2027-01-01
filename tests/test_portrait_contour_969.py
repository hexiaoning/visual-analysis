import unittest

import numpy as np

from portrait_contour_969 import coarse, fields, guarded, replay_pair, screen_route, seam


class ContourTests(unittest.TestCase):
    def test_track(self):
        path = np.array([1, 2, 2, 1, 0, 1])
        cost = np.ones((4, len(path)))
        cost[path, np.arange(len(path))] = 0.
        np.testing.assert_array_equal(seam(cost), path)
        with self.assertRaises(ValueError):
            seam(cost*np.nan)

    def test_flat(self):
        source = np.full((512, 512, 3), 127, np.uint8)
        a, b, curves = fields(source)
        self.assertEqual(len(curves), 3)
        self.assertFalse(a.any() or b.any())
        self.assertFalse(screen_route(source)[2])

    def test_stable_warp(self):
        source = np.full((512, 512, 3), 170, np.uint8)
        source[238:243, 150:230] = 20
        source[369:374, 210:304] = 15
        a, b, _ = fields(source)
        self.assertGreater(a.max(), 1.)
        for f in (a, b):
            self.assertLess(abs(np.diff(f, axis=0)).max(), 1.)
            self.assertTrue((f[:100] == 0.).all() or abs(f[:100]).max() < .01)

    def test_stationary(self):
        # Use full size for the face error region.
        grid = np.stack(np.mgrid[:512, :512][::-1], axis=-1).astype('f')
        a = np.full((512, 512, 3), 80., 'f')
        views, error = replay_pair(a, grid, grid*0.)
        self.assertEqual(error, 0.)
        for q in views:
            np.testing.assert_array_equal(q, a)

    def test_periodic(self):
        y, x = np.mgrid[:512, :512]
        q = 128.+40.*np.cos(x*1.7)+30.*np.sin(y*1.3)
        image = np.repeat(q[..., None], 3, axis=-1).astype(np.uint8)
        out, meta = guarded(image)
        self.assertTrue(meta['guarded'])
        self.assertEqual(len(out), 2)
        self.assertLess(out[1].std(), .5*image.std())

    def test_coarse_preserves_common_texture(self):
        rng = np.random.default_rng(969)
        q = rng.integers(80, 170, (512, 512, 3), dtype=np.uint8)
        views, ids = coarse(np.stack([q, q, q, q]))
        np.testing.assert_array_equal(views[2], views[3])
        self.assertEqual(ids, [1])