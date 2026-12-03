"""Exact preimages of an RGB8 block-mean, exposure, and quantization operator."""

from dataclasses import dataclass, field
from fractions import Fraction
import math
from numbers import Integral, Rational

import numpy as np


def _shape(shape):
    if (len(shape) != 3 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral)
                               for v in shape) or min(shape[:2]) < 1 or shape[2] != 3):
        raise ValueError("Expected a nonempty (height, width, 3) image shape")
    return int(shape[0]), int(shape[1])


def _rgb8(image):
    image = np.asarray(image)
    _shape(image.shape)
    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB pixels")
    return image


def _allocate_integer_moves(capacities, budget):
    """Distribute each row's budget within its per-pixel integer capacities."""
    # The next unit at level k costs 2*k+1. Fill whole levels, then
    # break the last tie in raster order.
    level = np.zeros((len(capacities), 1), dtype=np.int16)
    for step in (128, 64, 32, 16, 8, 4, 2, 1):
        trial = level + step
        fits = np.minimum(capacities, trial).sum(axis=1, dtype=np.int64) <= budget
        level[fits] = trial[fits]
    moves = np.minimum(capacities, level)
    remaining = budget - moves.sum(axis=1, dtype=np.int64)
    available = capacities > level
    moves += available & (np.cumsum(available, axis=1, dtype=np.int64) <= remaining[:, None])
    return moves


def _allocate_weighted_moves(capacities, budget, weights):
    """Take the least-cost capped increments for positive integer pixel weights."""
    weights = weights.astype(np.int32)
    low = np.zeros(len(weights), dtype=np.int32)
    high = 509 * weights.max(axis=1)
    while np.any(low < high):
        middle = (low + high) // 2
        levels = (middle[:, None] // weights + 1) // 2
        enough = np.minimum(capacities, levels).sum(axis=1, dtype=np.int64) >= budget
        high = np.where(enough, middle, high)
        low = np.where(enough, low, middle + 1)
    cutoff = low[:, None]
    moves = np.minimum(capacities, ((cutoff - 1) // weights + 1) // 2)
    remaining = budget - moves.sum(axis=1, dtype=np.int64)
    ties = (moves < capacities) & (weights * (2*moves + 1) == cutoff)
    moves += ties & (np.cumsum(ties, axis=1, dtype=np.int64) <= remaining[:, None])
    return moves


def minimum_gain_cover(intervals):
    """Cover positive, half-open gain intervals with the fewest rational gains."""
    remaining = []
    for low, high in intervals:
        if not isinstance(low, Rational) or (high is not None and not isinstance(high, Rational)):
            raise ValueError("Expected exact rational gain bounds")
        if low < 0 or (high is not None and high <= low):
            raise ValueError("Expected a nonempty positive gain interval")
        remaining.append((Fraction(low), Fraction(high) if high is not None else None))
    gains = []
    while remaining:
        right = min((high for _, high in remaining if high is not None), default=None)
        if right is None:
            gains.append(max(low for low, _ in remaining) + 1)
            break
        # Every remaining upper endpoint is at least right. A gain just before
        # right covers every interval starting strictly before it at once.
        left = max(low for low, _ in remaining if low < right)
        gains.append((left + right) / 2)
        remaining = [(low, high) for low, high in remaining if low >= right]
    return gains


@dataclass(frozen=True)
class BlockMeanCamera:
    """Round gain * channel mean + offset half-up, then clip to [0, 255]."""

    scale: int
    gain: Fraction = Fraction(1)
    offset: int = 0
    _cuts: np.ndarray = field(init=False, repr=False, compare=False)
    _lower: np.ndarray = field(init=False, repr=False, compare=False)
    _upper: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if isinstance(self.scale, bool) or not isinstance(self.scale, Integral) or self.scale < 1:
            raise ValueError("scale must be a positive integer")
        if isinstance(self.offset, bool) or not isinstance(self.offset, Integral):
            raise ValueError("offset must be an integer in RGB8 intensity units")
        if isinstance(self.gain, bool) or not isinstance(self.gain, Rational):
            raise ValueError("gain must be an exact rational, e.g. Fraction('0.75')")
        scale, offset = int(self.scale), int(self.offset)
        gain = Fraction(int(self.gain.numerator), int(self.gain.denominator))
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "offset", offset)
        object.__setattr__(self, "gain", gain)
        n = scale ** 2
        last = n * 255
        if last + 1 > np.iinfo(np.int64).max:
            raise ValueError("Block sum exceeds the int64 range")

        # cuts[y] is the first sum producing y or higher. Negative gain uses
        # the complementary sum (255*n - sum) so the cuts remain ascending.
        intercept = offset + (255 * gain if gain < 0 else 0)
        cuts = [0]
        for y in range(1, 256):
            if gain == 0:
                cut = 0 if y <= intercept else last + 1
            else:
                cut = math.ceil((y - Fraction(1, 2) - intercept) * n / abs(gain))
            cuts.append(min(last + 1, max(0, cut)))
        cuts.append(last + 1)
        cuts = np.array(cuts, dtype=np.int64)
        lower, upper = cuts[:-1], cuts[1:] - 1
        if gain < 0:
            lower, upper = last - upper, last - lower
        object.__setattr__(self, "_cuts", cuts[1:-1])
        object.__setattr__(self, "_lower", lower)
        object.__setattr__(self, "_upper", upper)

    def bounds(self, observation):
        """Inclusive sum bounds per observed channel. Lower > upper means infeasible."""
        obs = _rgb8(observation)
        return self._lower[obs], self._upper[obs]

    def blocks(self, sharp):
        """Rows follow observation (y, x, channel); columns follow in-block (y, x)."""
        sharp = _rgb8(sharp)
        h, w, _ = sharp.shape
        s = self.scale
        if h % s or w % s:
            raise ValueError("Sharp height and width must be multiples of scale")
        return sharp.reshape(h // s, s, w // s, s, 3).transpose(0, 2, 4, 1, 3).reshape(-1, s * s)

    def _protected_block_limits(self, rows, preserve, shape):
        h, w, _ = shape
        s = self.scale
        preserve = np.asarray(preserve)
        if preserve.shape != (h*s, w*s) or preserve.dtype != np.bool_:
            raise ValueError("Preserve mask must be a boolean image matching the proposal")
        count = s*s
        locked = preserve.reshape(h, s, w, s).transpose(0, 2, 1, 3).reshape(h*w, count)
        fixed = np.sum(rows.reshape(h*w, 3, count), where=locked[:, None, :], axis=2, dtype=np.int64)
        ceiling = fixed + (count-locked.sum(axis=1, dtype=np.int64))[:, None]*255
        return locked, fixed, ceiling

    def image(self, blocks, observation_shape):
        """Invert the block layout, checking integral RGB8 intensity values."""
        h, w = _shape(observation_shape)
        s = self.scale
        rows = np.asarray(blocks)
        if rows.shape != (h * w * 3, s * s) or rows.dtype.kind not in "iu":
            raise ValueError("Expected one integer block per observation channel")
        if rows.dtype != np.uint8 and (rows.min() < 0 or rows.max() > 255):
            raise ValueError("Block values must be in [0, 255]")
        return rows.astype(np.uint8, copy=False).reshape(h, w, 3, s, s).transpose(0, 3, 1, 4, 2).reshape(h*s, w*s, 3)

    def forward(self, sharp):
        sharp = _rgb8(sharp)
        sums = self.blocks(sharp).sum(axis=1, dtype=np.int64)
        if self.gain < 0:
            sums = self.scale ** 2 * 255 - sums
        levels = np.searchsorted(self._cuts, sums, side="right")
        return levels.astype(np.uint8).reshape(sharp.shape[0] // self.scale, sharp.shape[1] // self.scale, 3)

    def contains(self, observation, sharp):
        obs = _rgb8(observation)
        shape = (obs.shape[0] * self.scale, obs.shape[1] * self.scale, 3)
        sharp = np.asarray(sharp)
        return sharp.shape == shape and sharp.dtype == np.uint8 and np.array_equal(self.forward(sharp), obs)

    def mix_preimages(self, observation, first, second, second_weight):
        """Blend two matching images with one uint8 weight per observation block."""
        return self.mix_preimage_regions(observation, first, ((second, second_weight),))

    def mix_preimage_regions(self, observation, base, layers):
        """Blend compatible (image, uint8 block weights) layers in one rounding step.

        The base supplies the remaining weight in each block. Layer weights
        may overlap as long as their sum never exceeds 255.
        """
        obs = _rgb8(observation)
        lower, upper = self.bounds(obs)
        if np.any(lower > upper):
            raise ValueError("Mixture sources must reproduce the observation")
        return self.mix_sum_interval_regions(base, layers, lower, upper)

    def mix_sum_interval_regions(self, base, layers, lower, upper):
        """Blend RGB8 layers that share inclusive block sum intervals.

        Each layer has one byte weight per observation block and the base
        supplies the remaining weight. Pixels equal in all weighted sources
        remain unchanged. The integer result stays inside every interval.
        """
        shape, base, lower, upper = self._sum_interval_inputs(base, lower, upper)

        def compatible_rows(image):
            image = _rgb8(image)
            if image.shape != base.shape:
                raise ValueError("Mixture sources must reproduce the observation with matching dimensions")
            rows = self.blocks(image)
            totals = rows.sum(axis=1, dtype=np.int64).reshape(shape)
            if np.any((totals < lower) | (totals > upper)):
                raise ValueError("Mixture sources must reproduce the observation within the given sum intervals")
            return rows

        base_rows = compatible_rows(base)
        remaining = np.full((lower.size, 1), 255, dtype=np.int32)
        numerators = np.zeros_like(base_rows, dtype=np.int32)
        for source, weight in layers:
            weight = np.asarray(weight)
            if weight.shape != shape[:2] or weight.dtype != np.uint8:
                raise ValueError("Expected one uint8 mixture weight per observation block")
            rows = compatible_rows(source)
            alpha = np.repeat(weight.ravel(), 3)[:, None].astype(np.int32)
            remaining -= alpha
            if np.any(remaining < 0):
                raise ValueError("Layer weights must sum to at most 255 in every block")
            numerators += alpha * rows

        numerators += remaining * base_rows
        pixels, fractions = np.divmod(numerators, 255)
        # The weighted sum lies between the valid integer source sums.
        # Round that sum once and use the largest fractional pixel remainders
        # to allocate the required units without shifting any integral pixels.
        targets = (numerators.sum(axis=1, dtype=np.int64) + 127) // 255
        needed = targets - pixels.sum(axis=1, dtype=np.int64)
        rows = np.flatnonzero(needed)
        order = np.argsort(-fractions[rows], axis=1, kind="stable")
        use = np.arange(order.shape[1]) < needed[rows, None]
        pixels[rows[:, None], order] += use
        return self.image(pixels, shape)

    def feather_preimage_regions(self, observation, base, layers, *, guard_shadows=False):
        """Interpolate layer weights between block centers and retain exact replay.

        Every block whose weights stay constant retains its exact blockwise
        mixture. Only transition blocks can receive a color correction.
        """
        draft, locked = self._feather_preimage_draft(observation, base, layers)
        if locked.all():
            return draft
        smooth = self.project_smooth(observation, draft, preserve=locked)
        if guard_shadows:
            from portrait_guarded_preimage import limit_feather_correction
            return limit_feather_correction(self, observation, draft, smooth, locked)
        return smooth

    def _feather_preimage_draft(self, observation, base, layers):
        import cv2

        obs = _rgb8(observation)
        layers = tuple(layers)
        anchor = self.mix_preimage_regions(obs, base, layers)
        h, w = obs.shape[:2]
        n = self.scale
        base_pixels = np.asarray(base, dtype=np.float32)
        blended = base_pixels.copy()
        transitions = np.zeros((h * n, w * n), dtype=bool)
        for source, weight in layers:
            weight = np.asarray(weight)
            alpha = cv2.resize(weight.astype(np.float32), (w * n, h * n), interpolation=cv2.INTER_LINEAR)
            block_weights = weight.repeat(n, axis=0).repeat(n, axis=1)
            transitions |= np.abs(alpha - block_weights) > 1.e-4
            blended += (alpha[..., None] / 255.) * (source - base_pixels)
        changing = transitions.reshape(h, n, w, n).any(axis=(1, 3))
        locked = ~changing.repeat(n, axis=0).repeat(n, axis=1)
        if locked.all():
            return anchor, locked
        draft = np.clip(np.floor(blended + .5), 0, 255).astype(np.uint8)
        draft[locked] = anchor[locked]
        return draft, locked

    def positive_gain_interval(self, observation, sharp):
        """Return all positive gains able to produce observation from the unchanged sharp image.

        The block scale and offset come from this camera. The lower bound is inclusive
        unless it is zero, and the upper bound is exclusive. An upper bound of None
        means unbounded. A None result means no positive gain is compatible.
        """
        obs = _rgb8(observation)
        sharp = _rgb8(sharp)
        if sharp.shape != (obs.shape[0] * self.scale, obs.shape[1] * self.scale, 3):
            raise ValueError("Sharp dimensions do not match observation and scale")
        sums = self.blocks(sharp).sum(axis=1, dtype=np.int64)
        digit = obs.ravel()
        positive = sums > 0
        if np.any(digit[~positive] != min(255, max(0, self.offset))):
            return None
        n = self.scale ** 2
        lowest = np.full(256, 255*n + 1, dtype=np.int64)
        highest = np.zeros(256, dtype=np.int64)
        np.minimum.at(lowest, digit[positive], sums[positive])
        np.maximum.at(highest, digit[positive], sums[positive])

        lo, hi = Fraction(0), None
        for y in range(256):
            if highest[y] == 0:
                continue
            center = 2*(y-self.offset)
            if y > 0 and center > 1:
                lo = max(lo, Fraction((center-1)*n, 2*int(lowest[y])))
            if y < 255:
                cut = Fraction((center+1)*n, 2*int(highest[y]))
                hi = cut if hi is None else min(hi, cut)
        return None if hi is not None and lo >= hi else (lo, hi)

    def gain_band_intervals(self, observation, start, stop, *, anchor=None, preserve=None):
        """Cover the half-open positive gain band with exact integer sum intervals.

        Each item is (left, right, lower_sums, upper_sums). Any image with
        those sums replays the observation throughout [left, right). Choosing
        minimum sums at left gives the farthest possible right endpoint, so
        the greedy cover uses the fewest images for this camera band. With an
        anchor and preserve mask, use only sums attainable with those pixels
        held fixed. The anchor need not itself replay the whole band.
        """
        obs = _rgb8(observation)
        if (isinstance(start, bool) or isinstance(stop, bool)
                or not isinstance(start, Rational) or not isinstance(stop, Rational)
                or not 0 < start < stop):
            raise ValueError("Expected an increasing positive band of exact rational gains")
        left, finish = Fraction(start), Fraction(stop)
        area = self.scale ** 2
        capacity = 255 * area
        if (anchor is None) != (preserve is None):
            raise ValueError("Expected both an anchor and a preserve mask")
        fixed = ceiling = None
        if anchor is not None:
            anchor = _rgb8(anchor)
            if anchor.shape != (obs.shape[0] * self.scale, obs.shape[1] * self.scale, 3):
                raise ValueError("Sharp dimensions do not match observation and scale")
            _, fixed, ceiling = self._protected_block_limits(self.blocks(anchor), preserve, obs.shape)
            fixed, ceiling = fixed.reshape(obs.shape), ceiling.reshape(obs.shape)
        codes = [int(y) for y in np.unique(obs) if y < 255]
        limits = {y: Fraction((2 * (y - self.offset) + 1) * area, 2) for y in codes}
        while left < finish:
            camera = BlockMeanCamera(self.scale, left, self.offset)
            lower, upper = camera.bounds(obs)
            if fixed is not None:
                lower = np.maximum(lower, fixed)
                upper = np.minimum(upper, ceiling)
            if np.any(lower > upper):
                raise ValueError("Gain band contains an exposure with no RGB8 preimage")
            floor_by_code = np.zeros(256, dtype=np.int64)
            np.maximum.at(floor_by_code, obs.ravel(), lower.ravel())
            right = min((limits[y] / int(floor_by_code[y]) for y in codes if floor_by_code[y] > 0),
                        default=finish)
            right = min(right, finish)
            # At the excluded right endpoint, a sum at the upper threshold
            # is allowed. For every smaller gain that sum stays below it.
            cap_by_code = np.full(256, capacity, dtype=np.int64)
            for y, cutoff in limits.items():
                cap_by_code[y] = min(capacity, math.floor(cutoff / right))
            upper = cap_by_code[obs]
            if ceiling is not None:
                upper = np.minimum(upper, ceiling)
            yield left, right, lower, upper
            left = right

    def protected_low_gain_interval(self, observation, sharp, preserve):
        """Find gains below scale squared that allow editing only outside preserve.

        The positive-gain interval has an inclusive nonzero lower bound and an
        exclusive upper bound. Below this limit, each unsaturated quantization
        bin is at least one integer block sum wide, so the interval has no gaps.
        The camera's current gain is irrelevant, and its offset is held fixed.
        """
        obs = _rgb8(observation)
        sharp = _rgb8(sharp)
        h, w, _ = obs.shape
        s = self.scale
        if sharp.shape != (h*s, w*s, 3):
            raise ValueError("Sharp dimensions do not match observation and scale")
        count = s*s
        _, minimum, maximum = self._protected_block_limits(self.blocks(sharp), preserve, obs.shape)
        lo, hi = Fraction(0), Fraction(count)
        for level, fixed, attainable in zip(obs.ravel(), minimum.ravel(), maximum.ravel(), strict=True):
            center = 2*(int(level)-self.offset)
            if level and center > 1:
                if not attainable:
                    return None
                lo = max(lo, Fraction((center-1)*count, 2*int(attainable)))
            if level < 255:
                if center < 0:
                    return None
                if fixed:
                    hi = min(hi, Fraction((center+1)*count, 2*int(fixed)))
            if lo >= hi:
                return None
        return lo, hi

    def project(self, observation, proposal, *, preserve=None):
        """Find the closest exact preimage, holding pixels marked True fixed."""
        obs = _rgb8(observation)
        proposal = _rgb8(proposal)
        if proposal.shape != (obs.shape[0] * self.scale, obs.shape[1] * self.scale, 3):
            raise ValueError("Proposal dimensions do not match observation and scale")
        lower, upper = self.bounds(obs)
        if np.any(lower > upper):
            raise ValueError("Observation has no RGB8 preimage under this camera")
        return self._project_bounds(obs.shape, proposal, lower, upper, preserve)

    def project_matching_sums(self, proposal, anchor, *, preserve=None, weights=None, max_change=None):
        """Project onto the anchor's exact integer block sums at this scale.

        Masked pixels keep their proposal values. Equal block sums give the
        same replay for every gain and offset at the declared block grid.
        Optional integer weights from 1 to 255 price squared pixel changes,
        with the same price in each channel. An optional integer RGB limit per
        block bounds the absolute change of every pixel in that channel.
        """
        proposal = _rgb8(proposal)
        anchor = _rgb8(anchor)
        if proposal.shape != anchor.shape:
            raise ValueError("Proposal and anchor must have the same dimensions")
        s = self.scale
        h, w = anchor.shape[:2]
        if h % s or w % s:
            raise ValueError("Sharp height and width must be multiples of scale")
        if weights is not None:
            weights = np.asarray(weights)
            if (weights.shape != (h, w) or weights.dtype.kind not in 'iu'
                    or weights.min() < 1 or weights.max() > 255):
                raise ValueError("Expected one integer pixel weight in [1, 255] per pixel")
            weights = weights.astype(np.uint8, copy=False)
        if max_change is not None:
            max_change = np.asarray(max_change)
            if (max_change.shape != (h // s, w // s, 3) or max_change.dtype.kind not in 'iu'
                    or max_change.min() < 0 or max_change.max() > 255):
                raise ValueError("Expected integer channel limits in [0, 255] for each block")
            max_change = max_change.astype(np.int16, copy=False)
        region = np.s_[:, :]
        if preserve is not None:
            preserve = np.asarray(preserve)
            if preserve.shape != (h, w) or preserve.dtype != np.bool_:
                raise ValueError("Preserve mask must be a boolean image matching the proposal")
            changed = proposal[..., 0] != anchor[..., 0]
            changed |= proposal[..., 1] != anchor[..., 1]
            changed |= proposal[..., 2] != anchor[..., 2]
            rows = np.flatnonzero(changed.any(axis=1))
            if not len(rows):
                return proposal.copy()
            columns = np.flatnonzero(changed.any(axis=0))
            # Whole untouched blocks already have the required sums. Cropping
            # to block boundaries preserves each in-block raster tie break.
            top, bottom = rows[0] // s, rows[-1] // s + 1
            left, right = columns[0] // s, columns[-1] // s + 1
            region = np.s_[top * s:bottom * s, left * s:right * s]
            preserve = preserve[region]
            if max_change is not None:
                max_change = max_change[top:bottom, left:right]
        patch = proposal[region]
        shape = (patch.shape[0] // s, patch.shape[1] // s, 3)
        sums = self.blocks(anchor[region]).sum(axis=1, dtype=np.int64).reshape(shape)
        fixed = self._project_bounds(shape, patch, sums, sums, preserve,
                                     weights=weights[region] if weights is not None else None,
                                     max_change=max_change)
        if patch.shape == proposal.shape:
            return fixed
        result = proposal.copy()
        result[region] = fixed
        return result

    def redistribute_luminance(self, photo, decrease, compensation):
        """Reduce selected pixels and move common RGB offsets within each block.

        The decrease is capped by the darkest channel, and compensation is
        capped by the brightest. A block moves only the amount that both
        sides can accommodate. Channel differences and block sums are exact.
        """
        photo = _rgb8(photo)
        decrease, compensation = np.asarray(decrease), np.asarray(compensation)
        height, width = photo.shape[:2]
        side = self.scale
        if (height % side or width % side or decrease.shape != photo.shape[:2]
                or decrease.dtype.kind not in 'iu' or decrease.min() < 0 or decrease.max() > 255
                or compensation.shape != decrease.shape or compensation.dtype != np.bool_
                or np.any((decrease > 0) & compensation)):
            raise ValueError("Expected block-aligned RGB8 pixels and disjoint reduction and compensation masks")

        shape = (height//side, width//side)
        def blocks(plane):
            return plane.reshape(shape[0], side, shape[1], side).transpose(0, 2, 1, 3).reshape(-1, side*side)

        remove = blocks(np.minimum(decrease, photo.min(axis=2)).astype(np.int16))
        increase = blocks(np.where(compensation, 255 - photo.max(axis=2), 0).astype(np.int16))
        amount = np.minimum(remove.sum(axis=1, dtype=np.int64), increase.sum(axis=1, dtype=np.int64))
        active = np.flatnonzero(amount)
        offset = np.zeros_like(remove)
        offset[active] = (_allocate_integer_moves(increase[active], amount[active])
                          - _allocate_integer_moves(remove[active], amount[active]))
        plane = offset.reshape(*shape, side, side).transpose(0, 2, 1, 3).reshape(height, width)
        return (photo.astype(np.int16) + plane[..., None]).astype(np.uint8)

    def project_sum_intervals(self, proposal, lower, upper, *, preserve=None):
        """Project onto inclusive per-channel integer sum intervals."""
        shape, proposal, lower, upper = self._sum_interval_inputs(proposal, lower, upper)
        return self._project_bounds(shape, proposal, lower, upper, preserve)

    def _sum_interval_inputs(self, proposal, lower, upper):
        proposal = _rgb8(proposal)
        height, width = proposal.shape[:2]
        side = self.scale
        shape = (height // side, width // side, 3)
        lower, upper = np.asarray(lower), np.asarray(upper)
        if (height % side or width % side or lower.shape != shape or upper.shape != shape
                or lower.dtype.kind not in 'iu' or upper.dtype.kind not in 'iu'
                or lower.min() < 0 or upper.min() < 0 or lower.max() > side**2*255
                or upper.max() > side**2*255 or np.any(lower > upper)):
            raise ValueError('Expected one feasible integer sum interval per observation channel')
        return shape, proposal, lower.astype(np.int64, copy=False), upper.astype(np.int64, copy=False)

    def _project_bounds(self, shape, proposal, lower, upper, preserve, *, weights=None, max_change=None):
        rows = self.blocks(proposal).copy()
        pricing = None if weights is None else self.blocks(np.broadcast_to(weights[..., None], proposal.shape))
        limits = None if max_change is None else max_change.ravel()
        blocked = None
        if preserve is not None:
            blocked, fixed, ceiling = self._protected_block_limits(rows, preserve, shape)
            if np.any((lower.reshape(-1, 3) > ceiling) | (upper.reshape(-1, 3) < fixed)):
                raise ValueError("Observation cannot be reproduced with the protected pixels")
        sums = rows.sum(axis=1, dtype=np.int64)
        targets = np.clip(sums, lower.ravel(), upper.ravel())
        changed = np.flatnonzero(sums != targets)
        batch = max(1, 1_000_000 // rows.shape[1])
        for start in range(0, len(changed), batch):
            ids = changed[start:start + batch]
            values = rows[ids].astype(np.int16)
            delta = targets[ids] - sums[ids]
            direction = np.where(delta > 0, 1, -1).astype(np.int16)[:, None]
            capacities = np.where(direction > 0, 255 - values, values)
            if blocked is not None:
                capacities[blocked[ids // 3]] = 0
            budget = np.abs(delta)
            if limits is not None:
                np.minimum(capacities, limits[ids, None], out=capacities)
                if np.any(capacities.sum(axis=1, dtype=np.int64) < budget):
                    raise ValueError("Exact block sums are unreachable within the channel limits")
            moves = (_allocate_integer_moves(capacities, budget) if pricing is None
                     else _allocate_weighted_moves(capacities, budget, pricing[ids]))
            rows[ids] = values + direction * moves
        return self.image(rows, shape)

    def project_smooth(self, observation, proposal, *, preserve=None, feather=None):
        """Fit a smooth color field, then enforce exact block sums outside locked pixels."""
        obs = _rgb8(observation)
        proposal = _rgb8(proposal)
        h, w = obs.shape[:2]
        if proposal.shape != (h * self.scale, w * self.scale, 3):
            raise ValueError("Proposal dimensions do not match observation and scale")
        lower, upper = self.bounds(obs)
        if np.any(lower > upper):
            raise ValueError("Observation has no RGB8 preimage under this camera")
        return self.project_smooth_sum_intervals(proposal, lower, upper, preserve=preserve, feather=feather)

    def project_smooth_sum_intervals(self, proposal, lower, upper, *, preserve=None, feather=None):
        """Fit a smooth color field under inclusive integer block sum constraints.

        A feather radius in pixels gives the correction a cubic transition
        away from protected pixels, with zero slope at both ends.
        """
        import cv2

        shape, proposal, lower, upper = self._sum_interval_inputs(proposal, lower, upper)
        h, w = shape[:2]
        if preserve is not None:
            preserve = np.asarray(preserve)
            if preserve.shape != proposal.shape[:2] or preserve.dtype != np.bool_:
                raise ValueError("Preserve mask must be a boolean image matching the proposal")
        if feather is not None and (preserve is None or not np.isfinite(feather) or feather <= 0.):
            raise ValueError("Expected a positive feather radius and a preserve mask")
        blocks = self.blocks(proposal)
        sums = blocks.sum(axis=1, dtype=np.int64).reshape(shape)
        if np.all((sums >= lower) & (sums <= upper)):
            return proposal.copy()

        taper = None
        response = 1.
        if preserve is not None and preserve.any():
            _, fixed, ceiling = self._protected_block_limits(blocks, preserve, shape)
            if np.any((lower.reshape(-1, 3) > ceiling) | (upper.reshape(-1, 3) < fixed)):
                raise ValueError("Observation cannot be reproduced with the protected pixels")
            free = (~preserve).astype(np.uint8)
            distance = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_3)
            radius = max(1., self.scale / 4.) if feather is None else feather
            taper = np.minimum(1., distance / radius)
            if feather is not None:
                taper = taper * taper * (3. - 2. * taper)
            response = np.maximum(.04, cv2.resize(taper, (w, h), interpolation=cv2.INTER_AREA))[..., None]
            taper = taper[..., None]

        n = self.scale ** 2
        lower_mean, upper_mean = lower / n, upper / n
        # Aim just inside the quantizer bin so rounding the smooth result will
        # usually require little or no correction from the exact integer solver.
        margin = np.minimum(.25, (upper_mean - lower_mean) * .25)
        inner_low = (lower_mean + margin).astype(np.float32)
        inner_high = (upper_mean - margin).astype(np.float32)
        field = np.zeros(shape, dtype=np.float32)
        original = proposal.astype(np.float32)
        corrected = original
        for _ in range(64):
            measured = cv2.resize(corrected, (w, h), interpolation=cv2.INTER_AREA)
            residual = np.clip(measured, inner_low, inner_high) - measured
            if np.max(np.abs(residual)) <= .025:
                break
            if taper is None:
                field += residual
            else:
                field += residual / response
                np.clip(field, -510., 510., out=field)
            smooth = cv2.resize(field, (proposal.shape[1], proposal.shape[0]),
                                interpolation=cv2.INTER_LINEAR)
            if taper is not None:
                smooth *= taper
            corrected = np.clip(original + smooth, 0, 255)

        rounded = np.floor(corrected + .5).astype(np.uint8)
        return self._project_bounds(shape, rounded, lower, upper, preserve)

    def project_tone(self, observation, proposal):
        """Fit a smooth blend toward black or white before exact integer replay."""
        import cv2

        obs = _rgb8(observation)
        proposal = _rgb8(proposal)
        height, width = obs.shape[:2]
        raster = (width * self.scale, height * self.scale)
        if proposal.shape != (raster[1], raster[0], 3):
            raise ValueError("Proposal dimensions do not match observation and scale")
        if self.contains(obs, proposal):
            return proposal.copy()
        lower, upper = self.bounds(obs)
        if np.any(lower > upper):
            raise ValueError("Observation has no RGB8 preimage under this camera")
        area = self.scale ** 2
        margin = np.minimum(.25, (upper - lower) / (4 * area))
        low = (lower / area + margin).astype(np.float32)
        high = (upper / area - margin).astype(np.float32)
        original = proposal.astype(np.float32)
        tiles = original.reshape(height, self.scale, width, self.scale, 3)
        measured = original_means = tiles.mean(axis=(1, 3))
        bright_capacity = 255. - original_means

        # Bilinear interpolation uses at most three vertical and three horizontal
        # knots over a whole block. Cache their image-weighted contributions so
        # the iterations can measure replay at observation resolution.
        subpixel = (np.arange(self.scale, dtype=np.float32) + .5) / self.scale - .5
        basis = np.stack((np.maximum(-subpixel, 0.), 1. - np.abs(subpixel), np.maximum(subpixel, 0.)))
        black_response = np.einsum('ai,hiwjc,bj->abhwc', basis, tiles, basis, optimize=True) / area
        basis_mean = basis.mean(axis=1)
        white_response = 255. * np.outer(basis_mean, basis_mean)[..., None, None, None] - black_response
        neighbors = np.arange(-1, 2)[:, None]
        yy = np.clip(np.arange(height) + neighbors, 0, height - 1)[:, None, :, None]
        xx = np.clip(np.arange(width) + neighbors, 0, width - 1)[None, :, None, :]
        field = np.zeros(obs.shape, dtype=np.float32)
        best = field
        best_error = np.inf
        for iteration in range(65):
            residual = np.clip(measured, low, high) - measured
            error = float(np.square(residual).sum(dtype=np.float64))
            if error < best_error:
                best = field
                best_error = error
            if iteration == 64 or np.max(np.abs(residual)) <= .025:
                break

            # Cross zero on the correct side of the piecewise response. A direct
            # affine offset would clip pixels that still carry local detail.
            center = np.maximum(field, 0.) * bright_capacity + np.minimum(field, 0.) * original_means
            wanted = center + .85 * residual
            capacity = np.where(wanted >= 0., bright_capacity, original_means)
            field = np.clip(wanted / np.maximum(capacity, 1.), -1., 1.)
            local = field[yy, xx]
            changes = np.maximum(local, 0.) * white_response + np.minimum(local, 0.) * black_response
            measured = original_means + changes.sum(axis=(0, 1))

        white = cv2.resize(np.maximum(best, 0.), raster, interpolation=cv2.INTER_LINEAR)
        black = cv2.resize(np.maximum(-best, 0.), raster, interpolation=cv2.INTER_LINEAR)
        corrected = original * (1. - white - black) + 255. * white
        rounded = np.clip(np.floor(corrected + .5), 0, 255).astype(np.uint8)
        return self.project(obs, rounded)

    def reorder_by_luminance(self, observation, proposal, preimage, *, subdivisions=1):
        """Match the proposal's brightness order with exact RGB triples from the preimage.

        Split each camera block into equal square tiles. Each tile keeps its
        original multiset of RGB triples, including their channel sums. Within
        it, matching by B + 2G + R rank minimizes squared brightness error
        among such permutations. Equal brightness uses stable raster order.
        """
        proposal = _rgb8(proposal)
        preimage = _rgb8(preimage)
        if proposal.shape != preimage.shape or not self.contains(observation, preimage):
            raise ValueError("Expected a matching proposal and an exact RGB8 preimage")
        if (isinstance(subdivisions, (bool, np.bool_)) or not isinstance(subdivisions, Integral)
                or subdivisions < 1 or self.scale % subdivisions):
            raise ValueError("subdivisions must divide the camera block size")
        side = self.scale // int(subdivisions)
        height, width = proposal.shape[:2]
        ny, nx = height // side, width // side

        def tiles(image):
            return image.reshape(ny, side, nx, side, 3).transpose(0, 2, 1, 3, 4).reshape(ny * nx, side * side, 3)

        expected = tiles(proposal)
        colors = tiles(preimage)
        brightness = np.array([1, 2, 1], dtype=np.uint16)
        destination = np.argsort(expected @ brightness, axis=1, kind="stable")[..., None]
        source = np.argsort(colors @ brightness, axis=1, kind="stable")[..., None]
        ordered = np.take_along_axis(colors, source, axis=1)
        result = np.empty_like(colors)
        np.put_along_axis(result, destination, ordered, axis=1)
        raster = result.reshape(ny, nx, side, side, 3).transpose(0, 2, 1, 3, 4)
        return raster.reshape(preimage.shape)

    def project_gradient(self, observation, proposal, *, initial=None, preserve=None,
                         smoothness=24., replay_weight=96., iterations=36, smooth_repair=False):
        """Refine a preimage and keep initial pixels inside any preserve mask.

        With no initial image, the proposal supplies the protected values.
        """
        obs = _rgb8(observation)
        proposal = _rgb8(proposal)
        h, w = obs.shape[:2]
        if proposal.shape != (h*self.scale, w*self.scale, 3):
            raise ValueError("Proposal dimensions do not match observation and scale")
        lower, upper = self.bounds(obs)
        return self.project_gradient_sum_intervals(proposal, lower, upper, initial=initial, preserve=preserve,
                                                  smoothness=smoothness, replay_weight=replay_weight,
                                                  iterations=iterations, smooth_repair=smooth_repair)

    def project_gradient_sum_intervals(self, proposal, lower, upper, *, initial=None, preserve=None,
                                       smoothness=24., replay_weight=96., iterations=36, smooth_repair=False):
        """Minimize changes to local gradients while obeying inclusive block sums."""
        import cv2
        shape, proposal, lower, upper = self._sum_interval_inputs(proposal, lower, upper)
        h, w = shape[:2]
        height, width = proposal.shape[:2]
        # Leave headroom for the five-point stencil and extrapolated RGB differences.
        maximum_weight = float(np.finfo(np.float32).max)/65536.
        if not (0 <= smoothness <= maximum_weight and 0 < replay_weight <= maximum_weight
                and isinstance(iterations, Integral) and not isinstance(iterations, (bool, np.bool_))
                and iterations >= 1):
            raise ValueError("Expected smoothing and replay weights in the float32 safe range and positive iterations")
        def compatible(image):
            if image.shape != proposal.shape or image.dtype != np.uint8:
                return False
            sums = self.blocks(image).sum(axis=1, dtype=np.int64).reshape(shape)
            return np.all((sums >= lower) & (sums <= upper))

        if initial is not None:
            initial = np.asarray(initial)
            if not compatible(initial):
                raise ValueError("Initial image must already satisfy the replay intervals")
        if preserve is not None:
            preserve = np.asarray(preserve)
            if preserve.shape != proposal.shape[:2] or preserve.dtype != np.bool_:
                raise ValueError("Preserve mask must be a boolean image matching the proposal")
        if compatible(proposal) and (initial is None or preserve is None
                                     or np.array_equal(proposal[preserve], initial[preserve])):
            return proposal.copy()
        seed = (self.project_smooth_sum_intervals(proposal, lower, upper, preserve=preserve)
                if initial is None else initial)

        original = proposal.astype(np.float32)
        area = self.scale**2
        low = (lower/area).astype(np.float32)
        high = (upper/area).astype(np.float32)
        laplace = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], np.float32)
        step = np.float32(1./(1.+8.*smoothness+replay_weight))
        seed_delta = seed.astype(np.float32)-original
        previous = extrapolated = seed_delta
        for i in range(iterations):
            blurred = cv2.resize(original+extrapolated, (w,h), interpolation=cv2.INTER_AREA)
            mismatch = blurred - np.clip(blurred, low, high)
            repeated = cv2.resize(mismatch, (width,height), interpolation=cv2.INTER_NEAREST)
            edges = cv2.filter2D(extrapolated, -1, laplace, borderType=cv2.BORDER_REPLICATE)
            gradient = extrapolated + smoothness*edges + replay_weight*repeated
            refined = np.clip(original+extrapolated-step*gradient, 0., 255.) - original
            if preserve is not None:
                refined[preserve] = seed_delta[preserve]
            extrapolated = refined + (i/(i+3.))*(refined-previous)
            previous = refined

        corrected = np.floor(original + previous + .5).astype(np.uint8)
        repair = self.project_smooth_sum_intervals if smooth_repair else self.project_sum_intervals
        result = repair(corrected, lower, upper, preserve=preserve)

        def energy(delta):
            dx = np.diff(delta, axis=1)
            dy = np.diff(delta, axis=0)
            gradients = np.square(dx).sum(dtype=np.float64) + np.square(dy).sum(dtype=np.float64)
            return np.square(delta).sum(dtype=np.float64) + smoothness*gradients

        return result if energy(result.astype(np.float32)-original) < energy(seed_delta) else seed.copy()
