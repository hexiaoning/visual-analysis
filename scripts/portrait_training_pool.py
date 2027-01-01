"""Reserve intact RB2V video groups and bound training sample duplication."""
from collections import Counter
import hashlib

import numpy as np


def fingerprints(frames):
    if frames.dtype != np.uint8 or frames.ndim != 3 or frames.shape[0] != 5:
        raise ValueError("Need a blurred plane followed by four byte references")
    return tuple(hashlib.sha256(np.ascontiguousarray(v)).digest() for v in frames)


class TrainingPool:
    """Compare raw decoded luminance before interpolation or registration."""

    def __init__(self, allowed, known):
        self.allowed = frozenset(allowed)
        self.used = set()
        self.names = set()
        self.counts = Counter()
        for key, frames in known:
            if key in self.names:
                raise ValueError("Repeated existing sequence")
            self.names.add(key)
            self.used.update(fingerprints(frames))

    def include(self, key, frames):
        cohort, _, index = key.rpartition("-")
        if cohort not in self.allowed or not index.isdigit():
            raise ValueError("Outside reserved training videos")
        stamps = fingerprints(frames)
        if key in self.names or self.used.intersection(stamps):
            return False
        self.names.add(key)
        self.used.update(stamps)
        self.counts[cohort] += 1
        return True


def variation(frames):
    """Summarize post-registration differences within the central image area."""
    f = frames[:, 1:, 96:-96:2, 96:-96:2].astype('f')
    if f.shape[1] != 4 or f.size == 0:
        raise ValueError("Expected registered bursts with an interior region")
    return np.sqrt(np.mean(f.var(axis=1), axis=(1, 2)))
