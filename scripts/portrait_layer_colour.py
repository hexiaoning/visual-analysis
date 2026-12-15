"""Estimate local colour differences after separating two intensity layers.

Assumes equal-weight byte-space averaging. Unidentifiable broad colour casts
stay shared. A colour change must never create a second candidate by itself.
"""
import cv2
import numpy as np

from portrait_screen_hypotheses import _check


def _smooth(x, radius):
    size = round(1.2*radius)*2+1
    return cv2.blur(cv2.blur(x, (size, size)), (size, size))


def _detail(a, b, chroma, radius):
    """Ridge fit of observed colour detail to both intensity bands."""
    def avg(x):
        return _smooth(x, 1.9*radius)

    aa = avg(a*a)+3.
    bb = avg(b*b)+3.
    ab = avg(a*b)
    ac = avg(a[..., None]*chroma)
    bc = avg(b[..., None]*chroma)
    det = np.maximum(aa*bb-ab*ab, 9.)
    left = (a/det)[..., None]*(bb[..., None]*ac-ab[..., None]*bc)
    right = (b/det)[..., None]*(aa[..., None]*bc-ab[..., None]*ac)
    residual = chroma-left-right
    # Use little of the unexplained colour, and none on tied contrast.
    return .85*(left-right)+(.3*(aa-bb)/(aa+bb))[..., None]*residual


def _balanced(offset, bound):
    """Round within byte headroom and preserve the channel sum exactly."""
    offset -= offset.mean(2, keepdims=True)
    magnitude = np.abs(offset)
    scale = np.min(np.divide(bound, magnitude, out=np.ones_like(offset),
                             where=magnitude > 1.e-6), axis=2)
    offset *= np.minimum(scale, 1.)[..., None]
    change = np.rint(offset)
    excess = change.sum(2)
    y, x = np.nonzero(excess)
    if y.size:
        sign = excess[y, x]
        error = change[y, x]-offset[y, x]
        channel = np.argmax(error*sign[:, None], axis=1)
        change[y, x, channel] -= sign
    return change


def distribute(raw, pair):
    """Return two colour-adjusted layers. Both still average to the input."""
    _check(raw)
    first, second = pair
    _check(first)
    _check(second)
    src = raw.astype(np.float32)
    left, right = first.astype(np.float32), second.astype(np.float32)
    if not np.array_equal(left+right, 2.*src):
        raise ValueError('Expected two complementary layers')
    chroma = src-src.mean(2, keepdims=True)
    a, b = left.mean(2), right.mean(2)
    offset = np.zeros_like(src)
    for radius in (1.5, 3., 6., 12.):
        u, v, c = (_smooth(z, radius) for z in (a, b, chroma))
        offset += _detail(a-u, b-v, chroma-c, radius)
        a, b, chroma = u, v, c
    bound = np.minimum(np.minimum(left, right), 255.-np.maximum(left, right))
    change = _balanced(offset, bound)
    return np.uint8(left+change), np.uint8(right-change)
