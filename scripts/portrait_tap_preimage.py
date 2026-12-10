"""Count and address all RGB8 preimages of a non-wrapping horizontal shutter.

Each observed code is the half-up rounded positive weighted mean of two or
three consecutive source codes. Rows and channels are independent. The source
has one extra column per additional tap. Addressing is exact even when the
total number of source rasters exceeds machine integer capacity.
"""

from bisect import bisect_right
from functools import lru_cache
from itertools import accumulate, combinations
from math import prod
from operator import index

import numpy as np


class ShutterPath:
    """Finite-state suffix counts for one quantized sensor row and channel."""

    def __init__(self, weights, code_count=256):
        self.weights = tuple(index(weight) for weight in weights)
        self.levels = index(code_count)
        if not 2 <= len(self.weights) <= 3 or any(not 1 <= w <= 65535 for w in self.weights):
            raise ValueError("Provide two or three positive integer tap weights up to 65535")
        if not 2 <= self.levels <= 256:
            raise ValueError("Provide an alphabet of 2–256 codes")
        self.memory = len(self.weights) - 1
        self.shape = (self.levels,) * self.memory
        self.mass = sum(self.weights)
        digits = np.indices(self.shape, dtype=np.int32)
        self.previous = np.sum(np.int32(self.weights[:-1]).reshape((-1,) + (1,) * self.memory) * digits, axis=0)
        self.tail_indices = np.arange(self.levels)[None, :]
        self._digits = digits

    def window(self, observed):
        """Inclusive lower and exclusive upper source codes for a fixed prefix."""
        last = self.weights[-1]
        lo = ((2 * int(observed) - 1) * self.mass + 1) // 2 - self.previous
        hi = ((2 * int(observed) + 1) * self.mass + 1) // 2 - self.previous
        return ((lo + last - 1) // last).clip(0, self.levels), ((hi + last - 1) // last).clip(0, self.levels)

    def _row(self, observed):
        data = np.asarray(observed)
        if data.ndim != 1 or data.dtype.kind not in "ui" or np.any(data >= self.levels) or np.any(data < 0):
            raise ValueError("Expected a one-dimensional sequence of sensor codes")
        return data

    def _suffix(self, row, retain, window=None):
        table = np.ones(self.shape, dtype=object)
        history = [table] if retain else None
        interval = self.window if window is None else window
        for code in row[::-1]:
            low, high = interval(int(code))
            totals = np.zeros(self.shape[:-1] + (self.levels + 1,), dtype=object)
            np.cumsum(table, axis=-1, dtype=object, out=totals[..., 1:])
            if self.memory == 1:
                table = totals[high] - totals[low]
            else:
                table = totals[self.tail_indices, high] - totals[self.tail_indices, low]
            if retain:
                history.append(table)
            elif not np.any(table):
                return table, None
        return table, history[::-1] if retain else None

    def count(self, observed):
        table, _ = self._suffix(self._row(observed), False)
        return sum(table.ravel())

    def prepare(self, observed):
        """Build a reusable rank and unrank table for one observed row."""
        row = self._row(observed).copy()
        _, tables = self._suffix(row, True)
        return AddressedPath(self, row, tables)

    def nearest(self, observed, guide):
        """Find the exact least-squares source with lexicographic tie breaking."""
        row, desired = self._row(observed), self._row(guide)
        length = len(row) + self.memory
        if len(desired) != length:
            raise ValueError("The guide line does not have the required width")
        cost = (np.arange(self.levels, dtype=np.int64)[None, :] - np.int64(desired[:, None])) ** 2
        unreachable = length * (self.levels - 1) ** 2 + 1
        suffix = np.zeros(self.shape, dtype=np.int64)
        choices = []
        for i in range(len(row) - 1, -1, -1):
            low, high = self.window(row[i])
            objective = np.full(self.shape, unreachable, dtype=np.int64)
            chosen = np.zeros(self.shape, dtype=np.uint8)
            for offset in range(int(np.max(high - low))):
                code = low + offset
                good = code < high
                safe = code.clip(0, self.levels - 1)
                following = suffix[safe] if self.memory == 1 else suffix[self.tail_indices, safe]
                value = following + cost[i + self.memory, safe]
                improvement = good & (value < objective)
                np.copyto(objective, value, where=improvement)
                np.copyto(chosen, np.uint8(safe), where=improvement)
            suffix = objective
            choices.append(chosen)
        states = np.indices(self.shape)
        total = suffix + sum(cost[i, states[i]] for i in range(self.memory))
        best = int(total.argmin())
        if int(total.ravel()[best]) >= unreachable:
            return None
        answer = list(map(int, np.unravel_index(best, self.shape)))
        for i, path in enumerate(reversed(choices)):
            answer.append(int(path[tuple(answer[i:i + self.memory])]))
        return np.uint8(answer)

    def _reachability(self, row, low, high, retain):
        suffix = np.ones(self.shape, dtype=bool)
        history = [suffix] if retain else None
        for i in range(len(row) - 1, -1, -1):
            lo, end = self.window(row[i])
            lo = np.maximum(lo, low[i + self.memory])
            end = np.minimum(end, high[i + self.memory] + 1)
            totals = np.zeros(self.shape[:-1] + (self.levels + 1,), dtype=np.int32)
            np.cumsum(suffix, axis=-1, dtype=np.int32, out=totals[..., 1:])
            if self.memory == 1:
                suffix = totals[end] > totals[lo]
            else:
                suffix = totals[self.tail_indices, end] > totals[self.tail_indices, lo]
            if retain:
                history.append(suffix)
        initial = suffix.copy()
        for i, digit in enumerate(self._digits):
            initial &= (low[i] <= digit) & (digit <= high[i])
        return initial, history[::-1] if retain else None

    def marginals(self, observed):
        """Return the attainable minimum and maximum at every source pixel."""
        row = self._row(observed)
        length = len(row) + self.memory
        low = np.zeros(length, dtype=np.int32)
        high = np.full(length, self.levels - 1, dtype=np.int32)
        forward, suffix = self._reachability(row, low, high, True)
        if not forward.any():
            return None
        for i, positions in enumerate(np.nonzero(forward)):
            low[i], high[i] = positions.min(), positions.max()
        size = self.levels + 1
        for i, code in enumerate(row):
            start, stop = self.window(code)
            active = forward & (start < stop)
            block = 0 if self.memory == 1 else self.tail_indices * size
            begin = np.bincount((start + block)[active], minlength=self.levels ** (self.memory - 1) * size)
            end = np.bincount((stop + block)[active], minlength=begin.size)
            delta = (begin - end).reshape(self.shape[:-1] + (size,))
            forward = (np.cumsum(delta[..., :-1], axis=-1) > 0) & suffix[i + 1]
            values = np.nonzero(forward)[-1]
            if not values.size:
                raise ArithmeticError("A feasible path lost all its successors")
            low[i + self.memory], high[i + self.memory] = values.min(), values.max()
        return np.uint8(low), np.uint8(high)

    def minimax(self, observed):
        """Find a compatible row whose worst RGB code error is minimal.

        The error is measured against every source compatible with this row.
        """
        row = self._row(observed)
        ranges = self.marginals(row)
        if ranges is None:
            return None
        low, high = (np.int32(x) for x in ranges)
        left = (int(np.max(high - low)) + 1) // 2
        right = self.levels - 1

        def bounds(radius):
            return np.maximum(low, high - radius), np.minimum(high, low + radius)

        while left < right:
            radius = (left + right) // 2
            initial, _ = self._reachability(row, *bounds(radius), False)
            if initial.any():
                right = radius
            else:
                left = radius + 1
        lower, upper = bounds(left)
        initial, suffix = self._reachability(row, lower, upper, True)
        answer = list(map(int, np.argwhere(initial)[0]))
        for i, code in enumerate(row):
            state = tuple(answer[i:i + self.memory])
            start, end = self.window(code)
            k = i + self.memory
            lo, hi = max(int(start[state]), lower[k]), min(int(end[state]), upper[k] + 1)
            available = suffix[i + 1][(*state[1:], slice(lo, hi))]
            answer.append(int(lo + np.flatnonzero(available)[0]))
        return left, np.uint8(answer)


class AddressedPath:
    def __init__(self, model, observed, tables):
        self.model = model
        self.observed = observed
        self._tables = tables
        self._first = list(accumulate(tables[0].ravel(), initial=0))
        self.count = self._first[-1]

    def _interval(self, t, state):
        last = self.model.weights[-1]
        bias = sum(w * v for w, v in zip(self.model.weights[:-1], state, strict=True))
        seen = int(self.observed[t])
        low = ((2 * seen - 1) * self.model.mass + 1) // 2
        high = ((2 * seen + 1) * self.model.mass + 1) // 2
        return max(0, (low - bias + last - 1) // last), min(self.model.levels, (high - bias + last - 1) // last)

    def decode(self, address):
        rank = index(address)
        if not 0 <= rank < self.count:
            raise ValueError("The source address lies outside the exact preimage")
        first = bisect_right(self._first, rank) - 1
        current = list(map(int, np.unravel_index(first, self.model.shape)))
        rank -= self._first[first]
        for i, later in enumerate(self._tables[1:]):
            state = tuple(current[i:i + self.model.memory])
            low, high = self._interval(i, state)
            for code in range(low, high):
                length = later[(*state[1:], code)]
                if rank < length:
                    current.append(code)
                    break
                rank -= length
            else:
                raise ArithmeticError("A valid rank fell outside the stored suffix counts")
        return np.uint8(current)

    def encode(self, source):
        image = self.model._row(source)
        memory = self.model.memory
        if len(image) != len(self.observed) + memory:
            raise ValueError("The source line does not have the required width")
        at = tuple(map(int, image[:memory]))
        address = self._first[int(np.ravel_multi_index(at, self.model.shape))]
        for i, later in enumerate(self._tables[1:]):
            state = tuple(map(int, image[i:i + memory]))
            pixel = int(image[i + memory])
            low, high = self._interval(i, state)
            if not low <= pixel < high:
                raise ValueError("The source did not produce the declared sensor row")
            address += sum(later[(*state[1:], j)] for j in range(low, pixel))
        if not 0 <= address < self.count:
            raise ArithmeticError("An admitted source did not receive a valid address")
        return address


def replay(clear, weights):
    """Independently compute the non-wrapping half-up observation."""
    w = tuple(index(x) for x in weights)
    image = np.asarray(clear)
    if (not 2 <= len(w) <= 3 or any(not 1 <= k <= 65535 for k in w)
            or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3
            or image.shape[1] < len(w)):
        raise ValueError("Expected RGB8 source pixels and a valid two- or three-tap shutter")
    width = image.shape[1] + 1 - len(w)
    total = sum(k * np.int64(image[:, j:j + width]) for j, k in enumerate(w))
    return np.uint8((2 * total + sum(w)) // (2 * sum(w)))


def nearest_raster(observed, guide, weights):
    """Project a full RGB8 guide into the exact shutter preimage, if it exists."""
    model = ShutterPath(weights)
    raw, target = np.asarray(observed), np.asarray(guide)
    if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] != 3 or min(raw.shape[:2]) < 1:
        raise ValueError("Expected a nonempty RGB8 sensor image")
    expected = (raw.shape[0], raw.shape[1] + model.memory, 3)
    if target.shape != expected or target.dtype != np.uint8:
        raise ValueError("The source guide does not have the required raster shape")
    output = np.empty_like(target)
    for y, initial in enumerate(raw):
        for c, observed_line in enumerate(initial.T):
            inferred = model.nearest(observed_line, target[y, :, c])
            if inferred is None:
                return None
            output[y, :, c] = inferred
    return output


def count_shutter_union(observed, weights):
    """Count distinct RGB8 sources admitted by any of the same-width shutters.

    A shutter applies to the whole image. Intersect each camera subset on
    each line first, multiply the line counts, then apply inclusion-exclusion
    to those whole-image intersections. The counts dictionary uses zero-based
    shutter indexes and records zero for intersections implied empty.
    """
    raw = np.asarray(observed)
    if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] != 3 or min(raw.shape[:2]) < 1:
        raise ValueError("Expected a nonempty RGB8 sensor image")
    models = tuple(ShutterPath(w) for w in weights)
    if not models or any(m.memory != models[0].memory for m in models):
        raise ValueError("Provide a nonempty family of shutters with the same source width")

    counts = {}
    total = 0
    for n in range(1, len(models) + 1):
        for ids in combinations(range(len(models)), n):
            if n > 1 and any(not counts[sub] for sub in combinations(ids, n - 1)):
                counts[ids] = 0
                continue
            selected = tuple(models[i] for i in ids)

            @lru_cache(maxsize=256 if selected[0].memory == 1 else 16)
            def common(code):
                bounds = [m.window(code) for m in selected]
                lo = np.maximum.reduce([lo for lo, _ in bounds])
                hi = np.minimum.reduce([hi for _, hi in bounds])
                return lo, np.maximum(lo, hi)

            ways = 1
            for row in AddressedRaster._lines(raw):
                result, _ = selected[0]._suffix(row, False, common)
                ways *= sum(result.ravel())
                if not ways:
                    break
            counts[ids] = ways
            total += ways if n % 2 else -ways
    if total < 0:
        raise ArithmeticError("The shutter union count cannot be negative")
    return total, counts


class AddressedRaster:
    """A complete count and mixed-radix addressing for one RGB8 sensor image.

    Row tables are regenerated when encoding or decoding. This keeps at most
    one row's suffix tables in memory, regardless of the number of addresses.
    """

    def __init__(self, observed, weights):
        raw = np.asarray(observed)
        if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] != 3 or min(raw.shape[:2]) < 1:
            raise ValueError("Expected a nonempty RGB8 sensor image")
        self.raw = raw.copy()
        self.model = ShutterPath(weights)
        self.line_counts = tuple(self.model.count(line) for line in self._lines(self.raw))
        self.count = prod(self.line_counts)

    @staticmethod
    def _lines(frame):
        for row in frame:
            yield from row.T

    def decode_many(self, addresses):
        ranks = [index(a) for a in addresses]
        if any(not 0 <= a < self.count for a in ranks):
            raise ValueError("An address lies outside the exact raster preimage")
        frames = [np.empty((self.raw.shape[0], self.raw.shape[1] + self.model.memory, 3), np.uint8)
                  for _ in ranks]
        for i, (line, radix) in enumerate(zip(self._lines(self.raw), self.line_counts, strict=True)):
            if not frames:
                break
            row, channel = divmod(i, 3)
            table = self.model.prepare(line)
            if table.count != radix:
                raise ArithmeticError("Recreated row counts do not match the raster count")
            for j, frame in enumerate(frames):
                ranks[j], digit = divmod(ranks[j], radix)
                frame[row, :, channel] = table.decode(digit)
        if any(ranks):
            raise ArithmeticError("An exact raster address retained unused digits")
        return frames

    def encode_many(self, sources):
        photos = [np.asarray(s) for s in sources]
        expected = (self.raw.shape[0], self.raw.shape[1] + self.model.memory, 3)
        if any(p.dtype != np.uint8 or p.shape != expected for p in photos):
            raise ValueError("A source raster has the wrong size or code type")
        if not photos:
            return []
        result = [0] * len(photos)
        stride = 1
        for i, (line, radix) in enumerate(zip(self._lines(self.raw), self.line_counts, strict=True)):
            row, channel = divmod(i, 3)
            table = self.model.prepare(line)
            for j, p in enumerate(photos):
                result[j] += stride * table.encode(p[row, :, channel])
            stride *= radix
        return result
