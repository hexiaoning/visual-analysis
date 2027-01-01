"""Rank the frozen polyphase proposals by gains on similar training inputs."""
import numpy as np

from portrait_patch_972 import select


def describe(row, geo):
    edge = np.asarray(row['edge'], float)
    fit = np.asarray(row['fit'], float)
    transform = np.asarray(geo['source_to_face'], float)
    if edge.shape != (6,) or fit.shape != (6,) or transform.shape != (2, 3):
        raise ValueError("Bad polyphase measurements")
    scale = np.linalg.norm(transform[0, :2])
    if min(edge) <= 0 or scale <= 0:
        raise ValueError("Degenerate crop")
    x = np.r_[np.log(scale), geo['score'], geo['observed_fraction'],
              np.log(edge[0]), np.log1p(row['rms']), np.log(edge[1]/edge[0]),
              fit[1], np.log(edge[2:]/edge[1]), fit[2:]-fit[1]]
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite input")
    return x


def calibrate(x, hits):
    """Estimate gains relative to the anchor, valuing first coverage explicitly."""
    x, hits = np.asarray(x, float), np.asarray(hits)
    if (x.ndim != 2 or x.shape[1] != 15 or len(x) < 2 or not np.isfinite(x).all()
            or hits.shape != (len(x), 6, 4) or hits.dtype != np.bool_):
        raise ValueError("Expected aligned training features and binary frame hits")
    count = hits[:, 1:].sum(2)
    value = count + 2*(count > 0)
    return x.copy(), np.maximum(x.std(0), .001), value-value[:, :1]


def rank(x, model):
    samples, scale, gains = model
    x = np.asarray(x, float)
    if x.shape != (15,) or not np.isfinite(x).all():
        raise ValueError("Invalid ranking query")
    # Average across related dimensions so the four correlated heads do not
    # dominate detector quality, magnification or the input spectrum.
    delta = np.minimum(((samples-x)/scale)**2, 9.)
    dist = (delta[:, :3].mean(1)+delta[:, 3:7].mean(1)+
            delta[:, 7:11].mean(1)+delta[:, 11:].mean(1))/4.
    weight = np.exp(-2*dist)
    score = weight@gains/(weight.sum()+1.)
    return tuple(int(i)+1 for i in np.argsort(-score, kind='stable'))


def choose(row, geo, model, different):
    if row['guarded']:
        return [1]
    return select(row, rank(describe(row, geo), model), different)


def conservative(row, geo, model, different):
    """Keep the anchor when it already changes gradient direction substantially."""
    if row['guarded']:
        return [1]
    if row['fit'][1] < .95:
        return select(row, (1, 2, 3, 4, 5), different)
    return choose(row, geo, model, different)


def candidates(source, geo, models, calibration):
    """Reorder existing views without regenerating them or reading references."""
    from portrait_polyphase_976 import candidates as generate
    from portrait_retain_anchor import distinct_views

    pics, row = generate(source, models)
    if not row['guarded']:
        row['ids'] = conservative(row, geo, calibration, distinct_views(pics, source))
    return pics, row