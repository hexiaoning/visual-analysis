import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_appearance_screen as screen
import portrait_layered_features as layer
import portrait_motion_candidates as entry
from test_portrait_anatomical_grid import points


def landmarks():
    p = points()
    for j in (60, 68):
        p[j:j+8, 0] += [-25, -14, 0, 14, 25, 14, 0, -14]
    p[88:96] = [[210, 367], [230, 360], [256, 358], [282, 360],
                [302, 367], [282, 373], [256, 376], [230, 373]]
    return p


def face():
    img = np.full((512, 512, 3), [98, 140, 188], np.uint8)
    for x in (192, 320):
        cv2.ellipse(img, (x, 240), (25, 7), 0., 0., 360., (222,)*3, -1)
        cv2.circle(img, (x, 240), 6, (20,)*3, -1)
    cv2.ellipse(img, (256, 367), (46, 9), 0., 0., 360., (211,)*3, -1)
    return img


class LayeredTests(unittest.TestCase):
    def test_lid_covers_iris_within_one_pixel_at_center(self):
        p = landmarks()
        frame = layer._coordinates(p)
        y = layer._upper(p, frame, .50, 0.)
        self.assertAlmostEqual(y[240, 192], 0., delta=1.)
        self.assertLess(y[236, 192], -2.)
        self.assertGreater(y[244, 192], 1.)
        self.assertEqual(y[17, 24], 0.)

    def test_visible_teeth_require_bright_neutral_source(self):
        p = landmarks()
        frame = layer._coordinates(p)
        def options(img):
            return [layer._render(img, p, frame, (0., 0., 1., 1., 0., 16., teeth))
                    for teeth in (False, True)]
        dark, bright = options(face())
        self.assertGreater(int(bright[381, 256, 0])-int(dark[381, 256, 0]), 60)
        np.testing.assert_array_equal(bright[:340], dark[:340])
        img = np.full_like(dark, [35, 40, 190])
        left, right = options(img)
        np.testing.assert_array_equal(left, right)

    def test_only_consistent_proposals_and_unmodified_center(self):
        center = face()
        camera = layer.joint.BlockMeanCamera(16)
        raw = camera.forward(center)
        with patch.object(layer.geometry, 'locate', return_value=landmarks()):
            rows = list(layer.proposals(raw, center, 10., None))
            self.assertTrue(0 < len(rows) <= 8)
            for pic, error, j in rows:
                self.assertTrue(camera.contains(raw, pic))
                self.assertLessEqual(error**2, 200.)
                self.assertIn(j, range(8))
            self.assertFalse(list(layer.proposals(raw, center, 0., None)))
        np.testing.assert_array_equal(center, face())

    def test_unreliable_outlines_and_bad_source(self):
        center = face()
        raw = layer.joint.BlockMeanCamera(16).forward(center)
        with patch.object(layer.geometry, 'locate', return_value=points()):
            self.assertFalse(list(layer.proposals(raw, center, 10., None)))
        for img, err in [(255-center, 10.), (center, -1.), (center, np.nan)]:
            with self.assertRaises(ValueError):
                list(layer.proposals(raw, img, err, None))

    def test_layered_requires_preceding_stages(self):
        with self.assertRaisesRegex(ValueError, 'feature modes'):
            entry.predict(None, None, None, None, layered=True)
        with self.assertRaisesRegex(ValueError, 'joint screening'):
            screen.predict(None, None, None, None, None, layered=True)
        with self.assertRaisesRegex(ValueError, 'joint screening'):
            screen.select(None, [], [], None, layered=[])

    def test_viewing_scale_ignores_border_and_tiny_edits(self):
        first = face()
        tiny = first.copy()
        tiny[:120] = 0
        tiny[234:239, 185:190] = 255
        clear = first.copy()
        clear[355:380, 224:288] = 12
        result = screen._visible_subset([(31, tiny, {}), (4, first, {}), (32, clear, {})])
        self.assertEqual([j for j, _, _ in result], [4, 32])

    def test_opening_needs_consistent_direction_and_visible_change(self):
        a, b = face(), face()
        b[353:385, 214:298] = 25
        wide = landmarks()
        wide[93:96, 1] += 16.
        wide[33:51, 1] -= 9.
        narrow = landmarks()
        with patch('portrait_shape_statistics.locate', side_effect=[wide, wide, narrow, narrow]):
            self.assertTrue(entry._opening_difference([a, b], None)(0, 1))
        with patch('portrait_shape_statistics.locate', side_effect=[wide, narrow, narrow, wide]):
            self.assertFalse(entry._opening_difference([a, b], None)(0, 1))
        self.assertFalse(entry._opening_difference([a, a.copy()], None)(0, 1))
