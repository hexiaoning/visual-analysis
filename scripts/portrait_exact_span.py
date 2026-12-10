"""Measure exact squared distance to an affine image variation space."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np


@dataclass(frozen=True)
class SpanDistance:
    rank: int
    target_energies: tuple[int, ...]
    residual_energies: tuple[Fraction, ...]


def squared_residuals(directions, targets):
    """Return residual energies over all real combinations of integer rows.

    Targets are already expressed as differences from the affine center. A
    residual is a lower bound on the attainable squared error after adding
    RGB8, physical replay or discrete address restrictions to the same span.
    """
    a, b = np.asarray(directions), np.asarray(targets)
    if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or not b.size
            or a.dtype.kind not in "iu" or b.dtype.kind not in "iu"):
        raise ValueError("Expected integer direction and target matrices of a common width")
    amplitude = max(abs(int(edge)) for values in (a, b) if values.size
                    for edge in (values.min(), values.max()))
    arithmetic = np.int64 if b.shape[1] * amplitude**2 <= np.iinfo(np.int64).max else object
    rows = np.concatenate((a.astype(arithmetic), b.astype(arithmetic)), axis=0)
    gram = rows @ rows.T
    n = len(a)
    g = [[Fraction(int(x)) for x in line[:n]] for line in gram[:n]]
    y = [[Fraction(int(x)) for x in line[n:]] for line in gram[:n]]
    energy = tuple(int(gram[i, i]) for i in range(n, len(rows)))
    result = list(map(Fraction, energy))
    rank = 0
    for k in range(n):
        pivot = g[k][k]
        if pivot == 0:
            if any(g[k][k + 1:]) or any(y[k]):
                raise ArithmeticError("The integer Gram matrix lost positive semidefiniteness")
            continue
        if pivot < 0:
            raise ArithmeticError("An exact Gram pivot was negative")
        rank += 1
        result = [d - v*v/pivot for d, v in zip(result, y[k], strict=True)]
        for i in range(k + 1, n):
            weight = g[k][i] / pivot
            if not weight:
                continue
            for j in range(i, n):
                g[i][j] -= weight * g[k][j]
            y[i] = [v - weight*w for v, w in zip(y[i], y[k], strict=True)]
    if any(d < 0 for d in result):
        raise ArithmeticError("An exact distance was negative")
    return SpanDistance(rank, energy, tuple(result))
