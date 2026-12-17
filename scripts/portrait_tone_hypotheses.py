"""Estimate a monotone camera from one aligned low-resolution BGR8 observation.

Profile matching is an alternative lighting hypothesis, not skin-colour truth.
The exact response acts on sums, before rounding. The full-size preview is
for inspecting the effect on features and is not the exact forward operation.
"""
from dataclasses import dataclass

import cv2
import numpy as np

import portrait_octave_guides as octave
import portrait_opening as opening
import portrait_shared_appearance as shared
from portrait_preimage import BlockMeanCamera
from portrait_shutter_detail import different


def region(raw):
    if (not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or
            raw.shape not in ((32, 32, 3), (64, 64, 3))):
        raise ValueError("Expected a 32px or 64px BGR8 face")
    n = len(raw)
    y, x = np.indices((n, n))
    return raw[((x+.5-n/2)/(.233*n))**2 + ((y+.5-.55*n)/(.237*n))**2 < 1.]


def _check(profile, shape):
    p = np.asarray(profile, dtype=np.float64)
    if (p.shape != shape or not np.isfinite(p).all() or np.any(p < 0.) or
            np.any(p > 255.) or np.any(np.diff(p, axis=-2) < 0.)):
        raise ValueError("Expected sorted BGR percentiles in [0,255]")
    return p


def deviation(raw, profiles):
    """Distance to the nearest lighting profile, in intensity units."""
    sample = region(raw)
    profiles = _check(profiles, (4, 99, 3))
    values = np.percentile(sample, [5, 15, 30, 50, 70, 85, 95], axis=0)
    err = values - profiles[:, [4, 14, 29, 49, 69, 84, 94]]
    center = err.mean(axis=(1, 2))
    chroma = err.mean(axis=1) - center[:, None]
    spread = err - err.mean(axis=1, keepdims=True)
    cost = (.6*center**2 + 2.*np.mean(chroma**2, axis=1) +
            2.*np.mean(spread**2, axis=(1, 2)))
    return float(np.sqrt(cost.min()))


def calibrate(observations):
    """Fit one scale from training observations only. No reference photos at runtime."""
    samples = list(observations)
    if len(samples) < 3 or any(np.shape(x) != np.shape(samples[0]) for x in samples):
        raise ValueError("Expected at least three observations at one scale")
    values = np.stack([np.percentile(region(x), np.arange(1, 100), axis=0) for x in samples])
    groups = np.array_split(values[np.argsort(values[:, 49, 1])], 3)
    profiles = np.stack([np.median(v, axis=0).round(3) for v in (values, *groups)])
    threshold = np.percentile([deviation(x, profiles) for x in samples], 90)
    return profiles, float(threshold)


class Response:
    """The 255 per-channel boundaries between raw codes, in integer sum units."""

    def __init__(self, raw, target=None):
        sample = region(raw)
        self.side = len(raw)
        self.area = (512 // self.side)**2
        self.grid = BlockMeanCamera(512 // self.side)
        levels = np.arange(255) + .5
        curves = np.tile(levels, (3, 1))
        if target is not None:
            ref = _check(target, (99, 3))
            for ch in range(3):
                freq = np.bincount(sample[:, ch], minlength=256) / len(sample)
                x = np.interp(freq.cumsum()[:-1]*100, np.arange(1, 100), ref[:, ch])
                low, high = np.percentile(sample[:, ch], [4, 96])
                x += .75*(np.minimum(0., levels-low) + np.maximum(0., levels-high))
                y = cv2.GaussianBlur(np.clip(x, 0, 255)[None], (0, 0), 4.,
                                     borderType=cv2.BORDER_REPLICATE)[0]
                # Keep a positive slope even with repeated percentile values.
                curves[ch] = (1.-.88)*levels + .88*y
        self.cuts = np.ceil(curves*self.area).astype(np.int64)
        self.cuts.flags.writeable = False
        self.ranges = np.pad(self.cuts, ((0, 0), (1, 1)), mode='constant',
                             constant_values=(0, 255*self.area+1))
        if np.any(np.diff(self.ranges) <= 0):
            raise ArithmeticError("Unattainable tone code")
        self.ranges.flags.writeable = False

    def bounds(self, raw):
        if raw.shape != (self.side, self.side, 3) or raw.dtype != np.uint8:
            raise ValueError("Invalid observation")
        v = raw.astype(np.int64)
        ix = np.arange(3)
        return self.ranges[ix, v], self.ranges[ix, v+1]-1

    def invert(self, raw):
        low, high = self.bounds(raw)
        return np.rint((low+high)/(2*self.area)).astype(np.uint8)

    def forward(self, pic):
        if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
            raise ValueError("Expected a 512px BGR8 candidate")
        n = self.side
        z = pic.reshape(n, 512//n, n, 512//n, 3).sum((1, 3), dtype=np.int64)
        return np.stack([np.searchsorted(row, z[..., i], side='right')
                         for i, row in enumerate(self.cuts)], axis=2).astype(np.uint8)

    def preview(self, pic):
        table = np.stack([np.searchsorted(row, np.arange(256)*self.area, side='right')
                          for row in self.cuts], axis=1).astype(np.uint8)
        return cv2.LUT(pic, table[None])

    def project(self, raw, draft):
        result = self.grid.project_smooth_sum_intervals(draft, *self.bounds(raw))
        if not np.array_equal(self.forward(result), raw):
            raise ArithmeticError("Tone replay failed")
        return result


@dataclass
class Candidate:
    face: np.ndarray
    response: Response
    error: float
    adjusted: bool


def propose(raw, weights, target, decode):
    octave._validate(raw, weights)
    camera = Response(raw, target)
    x = camera.invert(raw)
    if target is not None:
        gray = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)[..., None]
        x = np.rint(.52*x + .48*gray).astype(np.uint8)
    draft = decode(octave._guide(x, weights, 1.))
    if not isinstance(draft, np.ndarray):
        raise ValueError("Expected an image decoder")
    error = float(np.mean((camera.forward(draft).astype(np.float32) - raw)**2)**.5)
    return Candidate(camera.project(raw, draft), camera, error, target is not None)


def distinction(first, second, infer):
    """Test the common display domain and require a stable change in opening."""
    a, b = (v.response.preview(v.face) for v in (first, second))
    if not (different(a, b) and different(b, a)):
        return None
    fine = shared.distance(shared.band(a, (.8, 4.)), shared.band(b, (.8, 4.)))
    return opening.change(opening.measure(first.face, infer), opening.measure(second.face, infer), fine)


def _prefer(raw, profiles, score, threshold):
    """Try correction on strong shadow or compression of the luminance range."""
    gray = np.array([.114, .587, .299])
    low, mid, high = np.percentile(region(raw) @ gray, [5, 50, 95])
    dark, typical, light = np.asarray(profiles[0])[[4, 49, 94]] @ gray
    shadow = mid < .5*typical and score > threshold
    muted = high-low < .6*(light-dark) and mid >= typical
    return bool(shadow or muted)


def prefer_adjustment(raw, profiles, threshold):
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid calibration threshold")
    return _prefer(raw, profiles, deviation(raw, profiles), threshold)


def predict(raw, weights, profiles, threshold, decode, infer):
    """Return one candidate or two distinct hypotheses, and the test outcome."""
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid calibration threshold")
    score = deviation(raw, profiles)
    first, other = [propose(raw, weights, target, decode) for target in (None, profiles[0])]
    reason = distinction(first, other, infer)
    if _prefer(raw, profiles, score, threshold):
        first, other = other, first
    return ([first, other] if reason else [first]), score, reason
