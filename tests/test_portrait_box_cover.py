from unittest import TestCase

import numpy as np

from portrait_box_cover import RGB8SourceBox, grow_box_cover


def box(lo, hi):
    return np.array(lo, np.uint8), np.array(hi, np.uint8)


class BoxCoverTest(TestCase):
    def test_combined_interval_must_pass_even_if_each_neighbor_passes(self):
        boxes = {
            "seed": box([102, 50], [104, 50]),
            "left": box([99, 50], [104, 50]),
            "right": box([102, 50], [107, 50]),
            "second component": box([102, 49], [104, 51]),
        }

        def accepts(lower, upper):
            return (upper.astype(int) - lower).sum() <= 7

        selected = grow_box_cover("seed", ("left", "right", "second component"), boxes, accepts, limit=4)
        self.assertEqual(selected.members, ("seed", "left", "second component"))
        np.testing.assert_array_equal(selected.lower, [99, 49])
        np.testing.assert_array_equal(selected.upper, [104, 51])
        np.testing.assert_array_equal(boxes["seed"][0], [102, 50])

    def test_a_failing_seed_cannot_create_a_cover(self):
        boxes = {0: box([2], [5]), 1: box([2], [2])}
        self.assertIsNone(grow_box_cover(0, (1,), boxes, lambda lo, hi: np.array_equal(lo, hi), limit=2))


class RGB8SourceBoxTest(TestCase):
    def test_decodes_every_address_including_a_full_byte_range(self):
        source = RGB8SourceBox(*box([254, 10, 0], [255, 10, 255]))
        self.assertEqual(source.count, 512)
        for address in (0, 255, 256, 511):
            first, last = divmod(address, 256)
            self.assertEqual(source.decode(address).tolist(), [254 + first, 10, last])
        with self.assertRaises(ValueError):
            source.decode(512)

    def test_counts_beyond_machine_integer_range(self):
        source = RGB8SourceBox(np.zeros(100, np.uint8), np.full(100, 255, np.uint8))
        self.assertEqual(source.count, 1 << 800)
        np.testing.assert_array_equal(source.decode(source.count - 1), source.upper)

    def test_separation_requires_strict_interval_separation(self):
        a = RGB8SourceBox(*box([0, 20], [50, 90]))
        b = RGB8SourceBox(*box([5, 70], [9, 80]))
        c = RGB8SourceBox(*box([5, 91], [9, 100]))
        self.assertIsNone(a.separating_channel(b))
        self.assertEqual(a.separating_channel(c), 1)
        self.assertEqual(c.separating_channel(a), 1)
