"""Brightness correction with exact local color and block-sum constraints."""
import cv2
import numpy as np


def match_luminance(picture, proposal):
    """Fit proposed brightness with fixed input chroma and exact block sums."""
    for p in (picture, proposal):
        if p.shape != (512, 512, 3) or p.dtype != np.uint8:
            raise ValueError("Expected aligned 512px BGR8 images")
    goal = cv2.cvtColor(proposal.astype(np.float32)-picture, cv2.COLOR_BGR2GRAY)
    lo = -picture.min(axis=2).astype(np.int32)
    hi = 255-picture.max(axis=2).astype(np.int32)
    change = np.rint(np.clip(goal, lo, hi)).astype(np.int32)
    # Each unit correction goes to the pixel with lowest squared-error cost.
    for row, col in np.argwhere(change.reshape(32, 16, 32, 16).sum(axis=(1, 3)) != 0):
        roi = np.s_[16*row:16*row+16, 16*col:16*col+16]
        block = change[roi]
        error = int(block.sum())
        direction = -1 if error > 0 else 1
        bound = lo[roi] if direction < 0 else hi[roi]
        remaining = abs(error)
        while remaining:
            penalty = direction*(block-goal[roi])
            penalty[block == bound] = np.inf
            eligible = np.flatnonzero(penalty.ravel() < penalty.min()+1.)
            count = min(remaining, len(eligible))
            if not count:
                raise ArithmeticError("Block balance failed")
            order = np.argsort(penalty.ravel()[eligible], kind="stable")
            block.flat[eligible[order[:count]]] += direction
            remaining -= count
    return (picture.astype(np.int32)+change[..., None]).astype(np.uint8)