from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from portrait_tap_preimage import AddressedRaster, ShutterPath, count_shutter_union, nearest_raster, replay


class PortraitTapPreimageTest(unittest.TestCase):
    def test_rank_unrank_and_optimal_guider_against_full_enumeration(self):
        for weights in ((1, 1), (3, 1), (1, 2, 1), (2, 1, 3)):
            with self.subTest(weights=weights):
                alphabet = 3
                length = 5
                guide = (0, 2, 1, 0, 2)
                solver = ShutterPath(weights, alphabet)
                expected = {}
                for row in product(range(alphabet), repeat=length):
                    seen = []
                    for i in range(length + 1 - len(weights)):
                        mean = sum(a * b for a, b in zip(weights, row[i:i + len(weights)]))
                        seen.append((2 * mean + sum(weights)) // (2 * sum(weights)))
                    expected.setdefault(tuple(seen), []).append(row)
                for seen in product(range(alphabet), repeat=length + 1 - len(weights)):
                    data = np.uint8(seen)
                    wanted = expected.get(seen, [])
                    index = solver.prepare(data)
                    self.assertEqual(index.count, len(wanted))
                    self.assertEqual(solver.count(data), len(wanted))
                    for address, row in enumerate(wanted):
                        np.testing.assert_array_equal(index.decode(address), row)
                        self.assertEqual(index.encode(np.uint8(row)), address)
                    projected = solver.nearest(data, np.uint8(guide))
                    ranges = solver.marginals(data)
                    worst = solver.minimax(data)
                    if wanted:
                        ideal = min(wanted, key=lambda row: sum((a - b) ** 2 for a, b in zip(row, guide)))
                        np.testing.assert_array_equal(projected, ideal)
                        expected_low = np.min(wanted, axis=0)
                        expected_high = np.max(wanted, axis=0)
                        np.testing.assert_array_equal(ranges, (expected_low, expected_high))

                        def radius(source):
                            return max(abs(a - b) for row in wanted for a, b in zip(source, row))

                        best = min(wanted, key=radius)
                        self.assertEqual(worst[0], radius(best))
                        np.testing.assert_array_equal(worst[1], best)
                    else:
                        self.assertIsNone(projected)
                        self.assertIsNone(ranges)
                        self.assertIsNone(worst)

    def test_count_exceeds_uint64_and_endpoint_addresses_remain_exact(self):
        solver = ShutterPath((1, 1))
        observed = np.full(88, 128, np.uint8)
        indexed = solver.prepare(observed)
        self.assertGreater(indexed.count, 2 ** 64)
        for address in (0, indexed.count // 2, indexed.count - 1):
            x = indexed.decode(address)
            self.assertEqual(indexed.encode(x), address)
            np.testing.assert_array_equal((np.int16(x[:-1]) + np.int16(x[1:]) + 1) // 2, observed)

    def test_color_raster_addresses_and_nearest_sources_replay_all_sensor_bytes(self):
        rng = np.random.default_rng(938)
        original = rng.integers(0, 256, size=(2, 6, 3), dtype=np.uint8)
        for weights in ((1, 2), (1, 2, 1)):
            with self.subTest(weights=weights):
                observed = replay(original, weights)
                domain = AddressedRaster(observed, weights)
                [address] = domain.encode_many([original])
                addresses = [0, address, domain.count - 1]
                outputs = domain.decode_many(addresses)
                self.assertEqual(domain.encode_many(outputs), addresses)
                np.testing.assert_array_equal(outputs[1], original)
                for output in outputs:
                    np.testing.assert_array_equal(replay(output, weights), observed)
                projected = nearest_raster(observed, original, weights)
                np.testing.assert_array_equal(projected, original)

    def test_impossible_paths_and_invalid_sources_are_rejected(self):
        observed = np.array([0, 255], np.uint8)
        solver = ShutterPath((1, 1))
        path = solver.prepare(observed)
        self.assertEqual(path.count, 0)
        self.assertIsNone(solver.nearest(observed, np.uint8([1, 1, 1])))
        with self.assertRaises(ValueError):
            path.decode(0)
        with self.assertRaises(ValueError):
            path.encode(np.uint8([0, 0, 255]))
        with self.assertRaises(ValueError):
            solver.nearest(np.uint8([10]), np.uint8([10]))
        with self.assertRaises(ValueError):
            ShutterPath((1, 0))
        with self.assertRaises(ValueError):
            solver.count(np.array([-1], dtype=np.int16))

    def test_shutter_union_deduplicates_overlapping_whole_rasters(self):
        raw = np.zeros((1, 2, 3), dtype=np.uint8)
        models = ((1, 1), (1, 2), (2, 1), (1, 2))
        compatible = [set() for _ in models]
        # For these taps an all-zero observation excludes every source
        # code >= 2, so the binary cube is a complete brute-force control.
        for digits in product((0, 1), repeat=9):
            frame = np.uint8(digits).reshape(1, 3, 3)
            for i, model in enumerate(models):
                if np.array_equal(replay(frame, model), raw):
                    compatible[i].add(digits)
        total, counts = count_shutter_union(raw, models)
        self.assertEqual(total, len(set.union(*compatible)))
        self.assertEqual(counts[(1, 3)], len(compatible[1]))
        self.assertEqual(counts[(0, 1, 2)], len(set.intersection(*compatible[:3])))
        with self.assertRaises(ValueError):
            count_shutter_union(raw, ((1, 1), (1, 2, 1)))


if __name__ == "__main__":
    unittest.main()
