"""Explore coordinated alternatives in a local portrait codebook."""

from numbers import Integral

import numpy as np


def directional_codebook_choices(logits, embedding, mask, *, edits, alternatives=5, directions=2):
    """Return a fixed-edit control and both signs of dominant local code changes."""
    scores = np.asarray(logits, dtype=np.float64)
    vectors = np.asarray(embedding, dtype=np.float64)
    active = np.asarray(mask)
    if (scores.ndim != 2 or not all(scores.shape) or vectors.ndim != 2 or len(vectors) != scores.shape[1]
            or not vectors.shape[1] or active.dtype != np.bool_ or active.shape != (len(scores),)
            or not np.isfinite(scores).all() or not np.isfinite(vectors).all()
            or not isinstance(edits, Integral) or not 1 <= edits <= active.sum()
            or not isinstance(alternatives, Integral) or not 2 <= alternatives <= scores.shape[1]
            or not isinstance(directions, Integral)
            or not 1 <= directions <= min(vectors.shape[1], active.sum() * (alternatives - 1))):
        raise ValueError("Expected finite logits and embeddings, a boolean support and valid candidate budgets")

    selected = np.flatnonzero(active)
    base = np.argmax(scores, axis=1)
    order = np.argsort(-scores[selected], axis=1, kind="stable")[:, :alternatives]
    leader = order[:, 0]
    changed = order[:, 1:]
    local = np.take_along_axis(scores[selected], order, axis=1)
    gaps = local[:, :1] - local[:, 1:]
    temperature = max(float(np.median(gaps)), 1.e-6)
    delta = vectors[changed] - vectors[leader, None]
    scale = max(float(np.median(np.linalg.norm(delta, axis=-1))), 1.e-6)
    delta /= scale
    weight = np.exp(-.5 * gaps / temperature)
    sketch = (delta * weight[..., None]).reshape(-1, vectors.shape[1])
    _, _, plane = np.linalg.svd(sketch, full_matrices=False)

    def update(tokens, priority):
        chosen = np.argsort(-priority, kind="stable")[:edits]
        result = base.copy()
        result[selected[chosen]] = tokens[chosen]
        return result

    portfolio = {"margin": update(changed[:, 0], -gaps[:, 0])}
    for i, axis in enumerate(plane[:directions]):
        axis = axis * (1. if axis[np.argmax(np.abs(axis))] >= 0. else -1.)
        projected = delta @ axis
        for sign in (1, -1):
            rating = sign * projected - .35 * gaps / temperature
            best = np.argmax(rating, axis=1)
            portfolio[f"axis-{i + 1}-{sign:+}"] = update(np.take_along_axis(changed, best[:, None], 1)[:, 0],
                                                        rating[np.arange(len(best)), best])
    return base, portfolio
