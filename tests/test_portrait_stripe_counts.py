from itertools import product
import unittest

import numpy as np

from portrait_stripe_counts import dependency_bands, minimum_chain_counts


class StripeCountTests(unittest.TestCase):
    def test_bands_partition_full_display_without_distant_dependencies(self):
        spans = [(0, 12), (7, 21), (14, 30), (23, 43), (39, 48)]
        bands = dependency_bands(spans, 48)
        self.assertEqual(len(bands), len(spans) - 1)
        pixels = []
        for i, (a, b) in enumerate(bands):
            for x in range(a, b):
                pixels.append(x)
                for j, (left, right) in enumerate(spans):
                    if left <= x < right:
                        self.assertIn(j, (i, i + 1))
        self.assertEqual(pixels, list(range(48)))

    def test_support_cannot_skip_a_neighbor(self):
        self.assertEqual(dependency_bands([(0, 1), (1, 2)], 2), ((0, 2),))
        self.assertEqual(dependency_bands([(0, 3), (2, 5), (3, 7)], 7), ((0, 3), (3, 7)))
        for spans in ([], [(1, 2)], [(0, 4), (1, 3)], [(0, 6), (2, 7), (5, 8)],
                      [(0, 6), (5, 9)], [(0, 2), (4, 4)], [(0, 1), (2.5, 5)]):
            with self.assertRaises(ValueError):
                dependency_bands(spans, 8)

    def test_all_thresholds_match_exhaustive_search(self):
        rng = np.random.default_rng(2)
        for widths in ((3, 5), (2, 4, 3, 5), (1, 1, 1), (2, 2, 2, 3, 4, 2)):
            costs = [rng.integers(0, 50, (17, i, j), dtype=np.uint16)
                     for i, j in zip(widths, widths[1:])]
            minima, addresses = minimum_chain_counts(costs)
            def evaluate(addr):
                return sum(cost[:, addr[i], addr[i + 1]].astype(np.int64)
                           for i, cost in enumerate(costs))
            expected = np.min([evaluate(addr) for addr in product(*map(range, widths))], axis=0)
            np.testing.assert_array_equal(minima, expected)
            for k, vector in enumerate(addresses):
                self.assertEqual(evaluate(vector)[k], expected[k])

    def test_parity_renders_capture_every_adjacent_pair(self):
        rng = np.random.default_rng(89)
        stripes, options, pixels = 5, 3, 12
        samples = rng.integers(-5, 5, (stripes, options, pixels))
        def render(labels):
            line = np.concatenate([samples[i, j] for i, j in enumerate(labels)])
            return np.abs(np.convolve(line, [2, 5, 6, 5, 2], mode="same"))
        spans = [(max(i * pixels - 2, 0), min((i + 1) * pixels + 2, pixels * stripes))
                 for i in range(stripes)]
        edges = dependency_bands(spans, pixels * stripes)
        cutoffs = np.array([1, 6, 17, 30, 50])
        costs = np.zeros((len(edges), len(cutoffs), options, options), np.int32)
        for a, b in product(range(options), repeat=2):
            labels = [a if i % 2 == 0 else b for i in range(stripes)]
            out = render(labels)
            for k, (i, j) in enumerate(edges):
                costs[k, :, labels[k], labels[k+1]] = (out[i:j, None] > cutoffs).sum(axis=0)
        seen = []
        for address in product(range(options), repeat=stripes):
            exact = (render(address)[:, None] > cutoffs).sum(axis=0)
            seen.append(exact)
            cached = sum(costs[i, :, l, r] for i, (l, r) in enumerate(zip(address, address[1:])))
            np.testing.assert_array_equal(cached, exact)
        np.testing.assert_array_equal(minimum_chain_counts(costs)[0], np.min(seen, axis=0))

    def test_chain_requires_compatible_counts(self):
        edge = np.zeros((1, 2, 2), np.int32)
        for bad in ([], [edge.astype(float)], [-edge - 1], [edge, edge[:, :1]],
                    [edge, edge[:0]], [edge[0]], [edge, np.repeat(edge, 2, axis=0)]):
            with self.assertRaises(ValueError):
                minimum_chain_counts(bad)
        with self.assertRaises(OverflowError):
            minimum_chain_counts([np.full((1, 1, 1), 2**63 - 1, np.int64)] * 2)

    def test_histogram_matches_all_independent_addresses(self):
        from collections import Counter
        from portrait_stripe_counts import independent_tail_histogram

        rows = [[0, 1, 1, -6], [0, -2], [0], [0, 1, -1, 0]]
        brute = [Counter() for _ in range(len(rows)+1)]
        for path in product(*[range(len(row)) for row in rows]):
            delta = sum(row[j] for j, row in zip(path, rows))
            brute[sum(j != 0 for j in path)][delta] += 1
        self.assertEqual(independent_tail_histogram(rows), brute)
        counts = independent_tail_histogram([[0, 0, 0]] * 64)
        self.assertEqual(sum(row.get(0, 0) for row in counts), 3**64)
        for invalid in ([], [[]], [[1, 0]], [[0., .1]]):
            with self.assertRaises(ValueError):
                independent_tail_histogram(invalid)
