from fractions import Fraction

import numpy as np
import pytest

from portrait_quantized_path import rounded_source_path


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
