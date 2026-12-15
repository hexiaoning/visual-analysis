"""Reproducible balanced sweeps over blur-conditioned local edit menus."""

from hashlib import sha256
from numbers import Integral

import numpy as np


def balanced_edits(image_digest, widths, block):
    """Return one independently decodable block of nonzero local choices.

    Widths include the baseline. Each column covers every available change
    once per complete cycle. A region with only its baseline stays fixed.
    Blocks depend on the input digest and block number, never on a target.
    """
    if not isinstance(image_digest, bytes) or len(image_digest) != 32:
        raise ValueError("Expected a SHA-256 digest of the blurry image")
    widths = tuple(widths)
    if (not widths or not isinstance(block, Integral) or not 0 <= block < 2**64
            or any(not isinstance(n, Integral) or not 1 <= n <= 256 for n in widths)):
        raise ValueError("Invalid block number or per-region menu size")
    length = max(1, max(map(int, widths)) - 1)
    labels = np.zeros((length, len(widths)), dtype=np.uint8)
    prefix = b"portrait-balanced-v1" + image_digest + int(block).to_bytes(8, 'big')
    for index, width in enumerate(widths):
        if width == 1:
            continue
        key = prefix + index.to_bytes(8, 'big')
        options = range(1, int(width))
        order = sorted(options, key=lambda n: sha256(key + bytes([n])).digest())
        labels[:, index] = np.resize(np.asarray(order, dtype=np.uint8), length)
    return labels
