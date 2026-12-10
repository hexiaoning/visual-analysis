from fractions import Fraction

import numpy as np
import pytest

from portrait_quantized_path import grouped_rounded_source_path, rounded_source_path


def test_mixed_parity_keeps_the_isolated_half_code_raster():
    start = np.uint8([0, 1, 4, 5])
    changes = np.int16([1, 1, -1, -1])
    result = [(time, pixels.tolist()) for time, pixels in rounded_source_path(start, changes, 1)]
    assert result == [
        (0, [0, 1, 4, 5]),
        (Fraction(1, 2), [0, 2, 4, 4]),
        (Fraction(3, 4), [1, 2, 3, 4]),
    ]


def test_end_boundary_has_no_state_beyond_one():
    start = np.uint8([6, 3])
    changes = np.int16([1, -1])
    result = [(time, pixels.tolist()) for time, pixels in rounded_source_path(start, changes, 2)]
    assert result == [(0, [6, 3]), (1, [6, 2])]


@pytest.mark.parametrize(
    "units,change",
    [(4, [6, 10, -14, 3]), (8, [28, -12, 13, -7]), (7, [14, -20, 29, -11])],
)
def test_path_matches_exact_direct_rounding_at_all_events_and_intervals(units, change):
    origin = [9, 10, 11, 12]
    crossing_times = {Fraction(0), Fraction(1)}
    for code, delta in zip(origin, change, strict=True):
        for lower in range(255):
            if delta:
                t = (Fraction(lower * 2 + 1, 2) - code) * units / delta
                if 0 < t < 1:
                    crossing_times.add(t)
    ordered = sorted(crossing_times)
    samples = sorted(crossing_times | {(a + b) / 2 for a, b in zip(ordered, ordered[1:])})
    expected = [
        tuple(round(code + t * delta / units) for code, delta in zip(origin, change, strict=True))
        for t in samples
    ]
    expected = list(dict.fromkeys(expected))
    found = list(rounded_source_path(np.uint8(origin), np.int16(change), units))
    assert [tuple(codes) for _, codes in found] == expected
    for t, codes in found:
        assert list(codes) == [round(code + t * delta / units) for code, delta in zip(origin, change)]


def test_reject_an_out_of_gamut_endpoint():
    with pytest.raises(ValueError):
        list(rounded_source_path(np.uint8([1]), np.int16([-5]), 4))


def test_grouped_path_expands_to_every_ungrouped_raster():
    rng = np.random.default_rng(642)
    for _ in range(20):
        start = rng.integers(0, 256, (7, 9, 3), dtype=np.uint8)
        end = (start.astype(np.int16) + rng.integers(-8, 9, start.shape)).clip(0, 255).astype(np.uint8)
        groups, path = grouped_rounded_source_path(start, end)
        changed = groups >= 0
        assert np.array_equal(changed, start != end)
        actual = []
        for parameter, offsets in path:
            pixels = start.copy()
            pixels[changed] = start[changed].astype(np.int16) + offsets[groups[changed]]
            actual.append((parameter, pixels.tobytes()))
        expected = [
            (parameter, pixels.tobytes())
            for parameter, pixels in rounded_source_path(start, end.astype(np.int16)-start, 1)
        ]
        assert actual == expected


def test_grouped_singletons_and_parity_at_ties():
    start = np.uint8([0, 2, 5, 7, 255])
    end = np.uint8([1, 3, 6, 8, 255])
    groups, path = grouped_rounded_source_path(start, end)
    assert groups.tolist() == [0, 0, 1, 1, -1]
    assert [(t, d.tolist()) for t, d in path] == [
        (0, [0, 0]), (Fraction(1, 2), [0, 1]), (Fraction(3, 4), [1, 1]),
    ]
    stationary, path = grouped_rounded_source_path(start, start)
    assert np.all(stationary == -1)
    assert [(t, d.tolist()) for t, d in path] == [(0, [])]
