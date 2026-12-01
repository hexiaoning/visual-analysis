"""Find coupled portrait motions that weakly affect the observed raster."""

import numpy as np


def ambiguity_directions(derivatives, weights, *, nuisance=None):
    """Return unit directions and sensor RMS slopes in increasing order.

    Rows are observable sensor channels and columns are geometric parameters.
    Optional nuisance columns describe changes, such as exposure, that may be
    refitted after moving the geometry.
    """
    changes = np.asarray(derivatives, dtype=np.float64)
    confidence = np.asarray(weights, dtype=np.float64)
    if (changes.ndim != 2 or not changes.size or confidence.shape != (len(changes),)
            or not np.isfinite(changes).all() or not np.isfinite(confidence).all()
            or np.any(confidence < 0) or not np.any(confidence > 0)):
        raise ValueError("Expected finite observation derivatives and nonnegative weights")

    normalized = confidence / confidence.max()
    scale = np.sqrt(normalized / normalized.sum())[:, None]
    visible = changes * scale
    if nuisance is not None:
        removable = np.asarray(nuisance, dtype=np.float64)
        if removable.ndim != 2 or removable.shape[0] != len(changes) or not np.isfinite(removable).all():
            raise ValueError("Nuisance changes must share the same rows as the observation")
        removable = removable * scale
        visible -= removable @ np.linalg.lstsq(removable, visible, rcond=None)[0]

    eigenvalues, directions = np.linalg.eigh(visible.T @ visible)
    directions = directions.T
    pivot = directions[np.arange(len(directions)), np.argmax(np.abs(directions), axis=1)]
    directions *= np.where(pivot < 0., -1., 1.)[:, None]
    return directions, np.sqrt(np.maximum(eigenvalues, 0.))
