import unittest

import cv2
import numpy as np

import portrait_contour_recall as edges


class ContourRecallTests(unittest.TestCase):
    def setUp(self):
        self.flat = np.full((512, 512, 3), 45, np.uint8)
        self.image = self.flat.copy()
        self.image[:, 187:213] = 180
        self.image[:, 250:280] = 180
        self.image[:, 310:330] = 180
        self.reference = edges.describe(self.image)

    def score(self, image, radius=3):
        return edges.compare(self.reference, edges.describe(image), radius)

    def test_exact(self):
        result = self.score(self.image, 0)
        self.assertEqual((result['recall'], result['precision']), (1., 1.))
        self.assertTrue(all(0 < total <= 80 for hits, total in result['reference'].values()))

    def test_radius_and_polarity(self):
        shifted = np.roll(self.image, 3, axis=1)
        self.assertEqual(self.score(shifted)['recall'], 1.)
        self.assertEqual(self.score(shifted, 2)['recall'], 0.)
        self.assertEqual(self.score(255-self.image)['recall'], 0.)

    def test_blur_and_overcontrast(self):
        self.assertEqual(self.score(cv2.GaussianBlur(self.image, (0, 0), 4.))['recall'], 0.)
        self.assertEqual(self.score((self.image > 100).astype(np.uint8)*255)['recall'], 0.)

    def test_added_edges_have_a_cost(self):
        other = self.image.copy()
        other[:, 150:161] = 180
        row = self.score(other)
        self.assertEqual(row['recall'], 1.)
        self.assertLess(row['precision'], 1.)

    def test_no_evidence(self):
        result = self.score(self.flat)
        self.assertEqual(result['recall'], 0.)
        self.assertIsNone(result['precision'])
        flat = edges.describe(self.flat)
        self.assertIsNone(edges.compare(flat, flat)['recall'])

    def test_input(self):
        with self.assertRaises(ValueError):
            self.score(self.flat, 9)
        with self.assertRaises(ValueError):
            edges.describe(self.image[:250])
