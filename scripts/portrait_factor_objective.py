"""Fit several categorical image components to the same measured feature field."""

from itertools import combinations

import numpy as np


class FactorObjective:
    """A squared residual with additive, finite-valued component contributions."""

    def __init__(self, options):
        self.options = tuple(np.asarray(group, dtype=np.float64) for group in options)
        if (not self.options or any(group.ndim != 2 or not all(group.shape)
                                    or not np.isfinite(group).all() for group in self.options)):
            raise ValueError("Expected finite nonempty factor options")
        lengths = {group.shape[1] for group in self.options}
        if len(lengths) != 1:
            raise ValueError("Factors must share their feature layout")
        self.dimensions = lengths.pop()
        self.squared = tuple(np.einsum("ij,ij->i", group, group) for group in self.options)
        self.cross = {}
        for a, b in combinations(range(len(self.options)), 2):
            value = 2 * (self.options[a] @ self.options[b].T)
            self.cross[a, b] = value
            self.cross[b, a] = value.T

    def fit(self, residual, start, coupled=(), sweeps=5):
        """Improve single levels and the specified pairs until a sweep stops changing."""
        residual = np.asarray(residual, dtype=np.float64)
        address = list(start)
        if (residual.shape != (self.dimensions,) or not np.isfinite(residual).all()
                or len(address) != len(self.options)
                or any(not isinstance(i, (int, np.integer)) or not 0 <= i < len(group)
                       for i, group in zip(address, self.options, strict=True))
                or not isinstance(sweeps, int) or sweeps < 1):
            raise ValueError("Invalid feature residual, start address or sweep count")
        moves = tuple((i,) for i in range(len(address))) + tuple(tuple(pair) for pair in coupled)
        if any(len(axes) not in (1, 2) or len(set(axes)) != len(axes)
               or not all(0 <= i < len(address) for i in axes) for axes in moves):
            raise ValueError("Each joint move must name two distinct factor indices")
        unary = tuple(norm + 2 * (group @ residual)
                      for norm, group in zip(self.squared, self.options, strict=True))

        def cost(axis, axes):
            value = unary[axis].copy()
            for other, level in enumerate(address):
                if other not in axes:
                    value += self.cross[axis, other][:, level]
            return value

        def energy(values):
            error = residual + sum(group[i] for group, i in zip(self.options, values, strict=True))
            return float(error @ error)

        before = energy(address)
        history = [before]
        for _ in range(sweeps):
            changed = False
            for axes in moves:
                values = cost(axes[0], axes)
                if len(axes) == 2:
                    values = values[:, None] + cost(axes[1], axes)[None, :] + self.cross[axes]
                current = tuple(address[axis] for axis in axes)
                best = np.unravel_index(np.argmin(values), values.shape)
                if values[current] > values[best] + 1.e-10 * max(1., abs(values[current])):
                    for axis, digit in zip(axes, best, strict=True):
                        address[axis] = int(digit)
                    changed = True
            if not changed:
                break
            history.append(energy(address))
        return tuple(address), history
