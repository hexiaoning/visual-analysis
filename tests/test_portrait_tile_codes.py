import unittest

import numpy as np

from portrait_tile_codes import TileCodes


class TileCodesTests(unittest.TestCase):
    def setUp(self):
        self.base = np.full((2, 3, 3), 128, np.uint8)
        self.boxes = [(0, 0, 1, 1), (0, 1, 2, 3)]
        self.menu = [np.broadcast_to(np.int8([0, -2, -2])[:, None, None, None], (3, 1, 1, 3)),
                     np.broadcast_to(np.int8([0, 3, -8])[:, None, None, None], (3, 2, 2, 3))]
        self.codes = TileCodes(self.base, self.boxes, self.menu)

    def test_complete_distinct_product_and_round_trip(self):
        self.assertEqual(self.codes.count, 6)
        np.testing.assert_array_equal(self.codes.decode(0), self.base)
        for i in range(6):
            pic = self.codes.decode(i)
            self.assertEqual(self.codes.nearest_address(pic), i)
            np.testing.assert_array_equal(pic[1, 0], self.base[1, 0])
        with self.assertRaises(IndexError):
            self.codes.decode(6)

    def test_projection_minimizes_full_rgb8_squared_error(self):
        rng = np.random.default_rng(65)
        for _ in range(10):
            target = rng.integers(0, 256, self.base.shape, dtype=np.uint8)
            errors = [np.square(self.codes.decode(i).astype(int) - target).sum() for i in range(6)]
            self.assertEqual(self.codes.nearest_address(target), np.argmin(errors))

    def test_arbitrary_precision_and_singular_tiles(self):
        frame = np.zeros((1, 110, 3), np.uint8)
        boxes = [(0, j, 1, j+1) for j in range(110)]
        menu = np.zeros((2, 1, 1, 3), np.int16)
        menu[1] = 255
        codes = TileCodes(frame, boxes, [menu] * 109 + [menu[:1]])
        self.assertEqual(codes.count, 1 << 109)
        address = 2**108 + 21
        self.assertEqual(codes.nearest_address(codes.decode(address)), address)

    def test_invalid_tiles_or_menus(self):
        with self.assertRaises(ValueError):
            TileCodes(self.base, [self.boxes[0]] * 2, [self.menu[0]] * 2)
        for delta in (128, -129):
            with self.assertRaises(ValueError):
                TileCodes(self.base, self.boxes[:1], [np.int16([0, delta])[:, None, None, None].repeat(3, 3)])
        with self.assertRaises(ValueError):
            TileCodes(self.base, self.boxes, self.menu[:1])
