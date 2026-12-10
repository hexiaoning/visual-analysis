"""Project a source displacement while admitting both signs of its camera response."""

import numpy as np


def _dot(left, right):
    return float(np.sum(left * right, dtype=np.float64))


class SensorPairBand:
    """Limit ±response about a known sensor residual by peak and RMS."""

    def __init__(self, residual, peak, rms):
        self.residual = np.asarray(residual, dtype=np.float32).copy()
        if (not self.residual.size or not np.all(np.isfinite(self.residual))
                or not np.isfinite(peak) or not np.isfinite(rms)
                or not 0 < rms <= peak):
            raise ValueError("Expected a finite sensor residual and positive limits")
        self.peak = float(peak)
        self.radius_squared = float(rms)**2 * self.residual.size
        self.center_squared = _dot(self.residual, self.residual)
        self.headroom = np.float32(self.peak) - np.abs(self.residual)
        if self.center_squared > self.radius_squared or np.any(self.headroom < 0):
            raise ValueError("The center residual must satisfy both sensor limits")

    def _project_energy(self, values):
        alignment = _dot(values, self.residual)
        farthest_squared = _dot(values, values) + self.center_squared + 2 * abs(alignment)
        if farthest_squared <= self.radius_squared:
            return values

        # Project to the more distant of the two ball centers first. If this
        # crosses the bisector, the closest solution lies on their intersection.
        sign = 1 if alignment >= 0 else -1
        offset = sign * self.residual
        scale = np.float32(np.sqrt(self.radius_squared / farthest_squared))
        single = scale * (values + offset) - offset
        if self.center_squared == 0.0 or sign * _dot(single, self.residual) >= 0:
            return single
        midplane = values - np.float32(alignment / self.center_squared) * self.residual
        cap_squared = max(0., self.radius_squared - self.center_squared)
        return midplane * np.float32(np.sqrt(min(
            1., cap_squared / max(_dot(midplane, midplane), 1.e-24))))

    def project(self, values, cycles=6):
        """Approximate the joint projection by alternating Dykstra corrections."""
        values = np.asarray(values, np.float32)
        if values.shape != self.residual.shape or cycles < 1:
            raise ValueError("Expected a matching sensor response and positive iteration count")
        clipped = np.clip(values, -self.headroom, self.headroom)
        projected = self._project_energy(clipped)
        if projected is clipped:
            return clipped
        box_error = values - clipped
        energy_error = clipped - projected
        for _ in range(1, cycles):
            to_box = projected + box_error
            clipped = np.clip(to_box, -self.headroom, self.headroom)
            box_error = to_box - clipped
            to_energy = clipped + energy_error
            projected = self._project_energy(to_energy)
            energy_error = to_energy - projected
        return projected


def solve_symmetric_source(target, room, forward, adjoint, norm_squared, band, *, steps):
    """Approximate the closest bounded source edit with mutually admissible signs.

    Both operators use normalized source and sensor values. Quantization can
    change feasibility and must be followed by an independent camera replay.
    """
    target = np.asarray(target, np.float32)
    room = np.broadcast_to(np.asarray(room, np.float32), target.shape)
    if (not target.size or not np.all(np.isfinite(target)) or not np.all(np.isfinite(room))
            or np.any(room < 0.) or not np.isfinite(norm_squared)
            or norm_squared <= 0 or steps < 1):
        raise ValueError("Expected a finite target, source headroom and positive solver budget")
    step = np.float32(.92 / np.sqrt(norm_squared))
    primal = np.zeros_like(target)
    lead = primal
    dual = np.zeros_like(band.residual)
    for _ in range(steps):
        sensor = forward(lead) + dual / step
        dual = step * (sensor - band.project(sensor))
        estimate = (primal + step * (target - adjoint(dual))) / (1. + step)
        updated = np.clip(estimate, -room, room)
        lead = 2. * updated - primal
        primal = updated
    return primal
