"""Uniform upper bound on the increase in best aligned error caused by selection."""
import numpy as np

import portrait_compatible_cover as cover
from portrait_texture_alignment import descriptors

# Recorded before these experiments (portrait-appearance-calibration-681).
TOLERANCES = (.01050599291920662, .03912418582320298)


def pairwise(states, textures, tolerances=TOLERANCES):
    """Dominate score changes for any *one* reference, including the best shift.

    At a fixed shift k the texture error is an RMS of a forward and a backward
    residual. Replacing candidate i by j changes these residuals only through
    texture[k] and texture[4]. The reverse triangle inequality gives a bound
    independent of the reference. Taking the maximum bound over shifts makes
    it valid even if the minimizing shift changes. A max with geometry retains
    the larger of the two bounds.
    """
    x = cover.states9(states)
    a = np.asarray(textures, dtype=np.float64)
    eps = np.asarray(tolerances, float)
    if (a.ndim != 3 or a.shape[:2] != (len(x), 9) or not a.shape[2]
            or not np.isfinite(a).all() or eps.shape != (2,)
            or not np.isfinite(eps).all() or min(eps) <= 0):
        raise ValueError('Expected nine texture offsets and two positive tolerances')
    geom = np.sqrt(np.mean((x[:, None, :6]-x[:, :6])**2, axis=2))
    d = np.empty((len(x), len(x)))
    # Compute one row at a time to bound memory on machines with shared GPU RAM.
    for j, feature in enumerate(a):
        delta = feature-a
        sq = np.einsum('ijk,ijk->ij', delta, delta)/a.shape[2]
        d[j] = np.sqrt((sq.max(1)+sq[:, 4])*.5)
    return np.maximum(d/eps[0], geom/eps[1])


def solve(distances, graph):
    _, allowed = cover._graph(graph)
    d = np.asarray(distances, float)
    if (d.shape != (len(allowed), len(allowed)) or not np.isfinite(d).all()
            or (d < 0.).any() or not np.array_equal(d, d.T) or d.diagonal().any()):
        raise ValueError('Expected a symmetric nonnegative distance matrix')
    # Include even candidates rejected for quality as targets, never as outputs.
    def rank(ids):
        bound = d[list(ids)].min(axis=0)
        return float(bound.max()), float(bound.mean()), -len(ids), ids

    selected = min(cover.maximal(graph), key=rank)
    ids = []
    while len(ids) < len(selected):
        ids.append(min((j for j in selected if j not in ids),
                       key=lambda k: rank(tuple(ids+[k]))))
    margin = d[ids].min(axis=0)
    return dict(ids=ids, bound=float(margin.max()), witness=int(margin.argmax()),
                nearest=[ids[j] for j in d[ids].argmin(axis=0)])


def evaluate(pics, graph):
    if len(pics) != len(graph['states']):
        raise ValueError('Missing final images')
    d = pairwise(graph['states'], [descriptors(pic) for pic in pics])
    return solve(d, graph)
