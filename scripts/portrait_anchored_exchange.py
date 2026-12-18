"""Fixed-size local exchanges against a distribution of whole-face geometries.

The directed radius always refers to the initial gallery, never to the last
iteration. It bounds the increase of nearest geometry distance for *any*
reference by triangle inequality. It makes no guarantee about texture or
identity. Costs and radii are in standardized RMS units.
"""
from itertools import combinations, islice

import numpy as np

from portrait_gallery_exchange import _bits, mask
from portrait_path_cover import geometry
from portrait_shape_atlas import SCALES


def _targets(center, calibration):
    z = np.asarray(calibration, float)
    if (z.ndim != 2 or z.shape[1] != 6 or not 12 <= len(z) <= 64
            or not np.isfinite(z).all() or np.abs(z).max() > 1000.):
        raise ValueError('Expected 12 to 64 six-axis calibration residuals')
    z = z / SCALES
    z *= np.minimum(1., 2.75/np.maximum(np.linalg.norm(z, axis=1), 1.e-8))[:, None]
    med = np.median(z, axis=0)
    a = z-med
    # Mix entire residuals, with both signs. Avoid sampling a Cartesian
    # product of individual eye, mouth and nose measurements.
    mix = (a[:, None]+a)/np.sqrt(2.)
    mirror = (a[:, None]-a)/np.sqrt(2.)
    points = center+np.vstack([z, med+mix.reshape(-1, 6), med+mirror.reshape(-1, 6)])
    points[:, [0, 4]] = np.maximum(points[:, [0, 4]], 0.)
    d = points[:len(z)]-center
    local = center+np.vstack([d, -d, d*.5, -d*.5])
    local[:, [0, 4]] = np.maximum(local[:, [0, 4]], 0.)
    # Give the uncombined calibration vectors and their reflections
    # comparable total weight to the much larger mixed distribution.
    weight = np.r_[np.ones(len(points)), np.full(len(local), (len(z)+1)//2)]
    return np.vstack([points, local]), weight/weight.sum()


def _distances(x, y):
    # Avoid allocating a targets x candidates x features tensor.
    return np.stack([np.sqrt(np.mean((y-p)**2, axis=1)) for p in x])


def solve(states, record, calibration, *, broad=False):
    """Find a one- or two-replacement local minimum with a fixed budget."""
    x = np.asarray(states, float)
    if (x.ndim != 2 or x.shape[1] != 6 or not 1 <= len(x) <= 128
            or not np.isfinite(x).all() or np.abs(x).max() > 1000.):
        raise ValueError('Invalid standardized geometry')
    valid = np.asarray([item['eligible'] for item in record['diagnostics']])
    edges = np.asarray(record['edges'])
    prior = list(record['ids'])
    n = len(x)
    if (type(broad) is not bool or valid.dtype != bool or valid.shape != (n,)
            or edges.dtype != bool or edges.shape != (n, n) or edges.diagonal().any()
            or not np.array_equal(edges, edges.T) or not prior
            or any(type(i) is not int or not 0 <= i < n or not valid[i] for i in prior)
            or len(set(prior)) != len(prior)
            or any(not edges[i, j] for i, j in combinations(prior, 2))):
        raise ValueError('Invalid initial gallery or visibility constraints')
    radius = .30 if broad else .25
    targets, weights = _targets(np.median(x[valid], axis=0), calibration)
    dist = _distances(x, targets)
    cost = (dist-dist[valid].min(axis=0))**2*weights
    shifts = _distances(x[prior], x)
    if broad:
        cost = np.hstack([cost, shifts.T**2*(.05/len(prior))])
    allowed = mask(valid)
    neighbors = [mask(row)&allowed for row in edges]
    witnesses = [mask(row <= radius) for row in shifts]
    current = tuple(sorted(prior))
    loss = float(cost[list(current)].min(axis=0).sum())
    initial = loss
    trace = []
    count = 0
    for _ in range(12):
        start = current
        for size in range(1, min(2, len(start))+1):
            for drop in combinations(start, size):
                kept = [i for i in start if i not in drop]
                pool = allowed
                for i in start:
                    pool = pool & neighbors[i] if i in kept else pool & ~(1 << i)
                if pool.bit_count() < size:
                    continue
                fixed = sum(1 << i for i in kept)
                need = [m for m in witnesses if not m & fixed]
                if any(not m & pool for m in need):
                    continue
                base = cost[kept].min(axis=0) if kept else cost.max(axis=0)
                offers = (js for js in combinations(_bits(pool), size)
                          if (size == 1 or edges[js[0], js[1]])
                          and all(any(m >> i & 1 for i in js) for m in need))
                while True:
                    batch = list(islice(offers, 32))
                    if not batch:
                        break
                    scores = np.minimum(cost[batch].min(axis=1), base).sum(axis=1)
                    count += len(batch)
                    k = scores.argmin()
                    if scores[k] < loss-1.e-10:
                        loss = float(scores[k])
                        current = tuple(sorted(kept+list(batch[k])))
        if start == current:
            break
        trace.append(dict(removed=sorted(set(start)-set(current)),
                          added=sorted(set(current)-set(start)), loss=loss))
    ids = [i for i in prior if i in current]+[i for i in current if i not in prior]
    witness = [ids[i] for i in shifts[:, ids].argmin(axis=1)]
    distances = [float(shifts[j, i]) for j, i in enumerate(witness)]
    if max(distances) > radius:
        raise ArithmeticError('Original gallery no longer represented')
    return dict(prior=prior, ids=ids, trace=trace, initial=initial, loss=loss, count=count,
                radius=radius, witness=witness, distances=distances, targets=len(targets))


def exchange(points, record, calibration, *, broad=False):
    return solve(geometry(points), record, calibration, broad=broad)
