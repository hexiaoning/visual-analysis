import unittest

import cv2
import numpy as np

from portrait_screen_alternatives import (
    agreement, band, choose, distance, document, register, section, trial,
)


def face():
    x = np.full((512, 512, 3), 115, np.uint8)
    for cx in (193, 319):
        cv2.ellipse(x, (cx, 240), (28, 9), 0, 0, 360, (38, 46, 57), 3)
        cv2.circle(x, (cx, 240), 8, (15, 21, 25), -1)
    cv2.line(x, (256, 290), (238, 321), (63, 56, 64), 4)
    cv2.line(x, (218, 369), (294, 371), (37, 45, 67), 4)
    return x


def entry(name, photo, **changes):
    stats = dict(mean=.85, min=.7, pre_detail=3., detail=3., correlation=.90)
    stats.update(changes)
    return name, photo, stats


class ScreenAlternativesTests(unittest.TestCase):
    def test_no_structure_has_no_evidence(self):
        flat = np.zeros((512, 512), np.float32)
        self.assertEqual(max(agreement(flat, flat).values()), 0.)
        self.assertEqual(max(distance(flat, flat).values()), 0.)
        crop = np.zeros((512, 512, 3), np.uint8)
        self.assertFalse(choose(list(trial(crop, lambda x: x)))[0])

    def test_tone_and_jitter_do_not_create_second_appearance(self):
        image = face()
        offset = np.roll(image, (2, -1), axis=(0, 1))
        other = np.uint8(offset*.85+21)
        kept, gaps = choose([entry("a", image), entry("b", other)])
        self.assertEqual(len(kept), 1)
        self.assertLess(max(gaps["b"].values()), .01)

    def test_distinct_feature_survives_after_duplicate(self):
        image = face()
        changed = image.copy()
        cv2.rectangle(changed, (202, 346), (304, 396), (115,)*3, -1)
        cv2.ellipse(changed, (256, 378), (34, 15), 0, 0, 360, (39,)*3, -1)
        rows = [entry("same", image), entry("new", changed), entry("first", image, mean=.94)]
        kept, gaps = choose(rows)
        self.assertEqual([r[0] for r in kept], ["first", "new"])
        self.assertGreater(gaps["new"]["mouth"], .4)
        self.assertLess(gaps["new"]["left"], .01)

    def test_preblend_failure_cannot_be_hidden_by_replay(self):
        image = face()
        for key, value in (("mean", .5), ("min", .28), ("pre_detail", .2),
                           ("detail", 15.), ("correlation", .6), ("mean", np.nan)):
            self.assertFalse(choose([entry("bad", image, **{key: value})])[0])

    def test_single_image_generator_and_local_document(self):
        original = face()
        image = original.copy()
        calls = []
        def predictor(x):
            calls.append(x.shape)
            return x.copy()
        proposals = list(trial(image, predictor))
        self.assertEqual(calls, [image.shape]*3)
        np.testing.assert_array_equal(image, original)
        for _, photo, stats in proposals:
            self.assertEqual(photo.shape, image.shape)
            self.assertEqual(photo.dtype, np.uint8)
            self.assertEqual(set(stats["local"]), {"left", "right", "nose", "mouth"})
        html = document([section("<script>", image, proposals[:1], {})])
        self.assertIn("39 个预测", html)
        self.assertNotIn("<script>", html)
        self.assertNotIn("https:", html)
        self.assertEqual(html.count("data:image/jpeg;base64,"), 3)
        self.assertIn("没有通过筛选", section("blank", image, [], {}))
        with self.assertRaises(ValueError):
            register(image, image[:-1])
        with self.assertRaises(ValueError):
            band(image.astype(float), (1., 4.))
