"""Resolve reversal ambiguity in several seven-frame predictions of one exposure."""
from itertools import product

import cv2
import numpy as np


def synchronize(descriptors):
    """Exactly maximize squared signed sum. Fix the first orientation as gauge."""
    if (descriptors.ndim != 2 or not 1 <= len(descriptors) <= 8
            or not descriptors.shape[1] or not np.isfinite(descriptors).all()):
        raise ValueError("Expected 1 to 8 finite nonempty descriptors")
    values = descriptors.astype('d')
    values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1.e-8)
    signs = np.array([(1, *tail) for tail in product((1, -1), repeat=len(values)-1)])
    energy = ((signs @ (values @ values.T))*signs).sum(1)
    return signs[energy.argmax()], float(energy.max()/len(values)**2)


def reconcile(sequences):
    """Return a globally oriented sequence and one allowing each pair to reverse.

    Only use facial motion inside the crop to pick signs. In the second version
    choose the global polarity of each pair by matching the first solution.
    Both outputs conserve the mean over time and over transformed inputs.
    """
    if (sequences.ndim != 5 or not 1 <= len(sequences) <= 8
            or sequences.shape[1:] != (7, 240, 240, 3)
            or not np.isfinite(sequences).all()):
        raise ValueError("Expected seven 240px BGR images per view")
    seq = sequences.astype('f')
    odd = .5*(seq[:, :3] - seq[:, -1:3:-1])
    even = .5*(seq[:, :3] + seq[:, -1:3:-1])
    feature = np.empty((len(seq), 3, 60, 68), dtype='f')
    for i, frames in enumerate(odd):
        for j, frame in enumerate(frames):
            y = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            feature[i, j] = cv2.resize(y[80:200, 52:188], (68, 60), interpolation=cv2.INTER_AREA)
    signs, strength = synchronize(feature.reshape(len(seq), -1))
    global_odd = np.einsum('v,vthwc->thwc', signs.astype('f'), odd)/len(seq)
    individual = []
    strengths = []
    for j in range(3):
        p, score = synchronize(feature[:, j].reshape(len(seq), -1))
        if p @ signs < 0:
            p = -p
        individual.append(np.einsum('v,vhwc->hwc', p.astype('f'), odd[:, j])/len(seq))
        strengths.append(score)
    center = seq[:, 3:4].mean(0)
    midpoint = even.mean(0)

    def assemble(delta):
        return np.concatenate((midpoint+delta, center, (midpoint-delta)[::-1]))

    return assemble(global_odd), assemble(np.stack(individual)), signs, [strength, *strengths]


def match_exposure(observed, frames, gain):
    """Constrain each pixel's time average before and after 8-bit encoding.

    This is an equal-weight box exposure in encoded RGB. No motion labels or
    additional frames are required at inference. Scale centered residuals
    uniformly at each pixel to prevent clipping, then round cumulatively.
    """
    if (observed.shape not in ((240, 240, 3), (512, 512, 3)) or observed.dtype != np.uint8
            or frames.shape != (7, *observed.shape) or not np.isfinite(frames).all()
            or not np.isfinite(gain) or not 0 <= gain <= 4):
        raise ValueError("Invalid observation, sequence or gain")
    delta = frames.astype('d')
    delta -= delta.mean(axis=0)
    high = (255.-observed)/np.maximum(delta.max(axis=0), 1.e-10)
    low = observed/np.maximum(-delta.min(axis=0), 1.e-10)
    adjusted = observed + delta*np.minimum(gain, np.minimum(high, low))
    totals = np.floor(np.cumsum(adjusted, axis=0)+.5).astype('i')
    # At half-integer ties roundoff can move a saturated increment one
    # level outside [0,255]. Restrict prefixes to feasible remaining sums.
    target = observed.astype('i') * 7
    previous = 0
    for j in range(7):
        low = np.maximum(previous, target-(6-j)*255)
        high = np.minimum(previous+255, target)
        np.clip(totals[j], low, high, out=totals[j])
        previous = totals[j]
    encoded = np.diff(totals, axis=0, prepend=np.zeros_like(totals[:1]))
    if (encoded.min() < 0 or encoded.max() > 255
            or not np.array_equal(encoded.sum(axis=0), observed.astype('i')*7)):
        raise ArithmeticError("Invalid integrated exposure")
    return encoded.astype('uint8')
