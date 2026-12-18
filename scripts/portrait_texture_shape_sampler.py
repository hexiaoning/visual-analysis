"""Cover shape uncertainty using texture-conditioned starting faces."""
import numpy as np

import portrait_brow_eye_budget as budget
import portrait_gradient_transport as gradient
import portrait_shape_posterior as pose

LABELS = gradient.LABELS[:5] + tuple('shape-texture-'+str(i+1) for i in range(8))


def motions(raw, starts, model, infer, *, render):
    """Drive full-resolution motion from post-render feedback for each trial.

    The starts must share an aligned frame. A camera-specific renderer may
    project the intermediate drafts before measuring the response.
    """
    if (len(starts) != 5 or not isinstance(raw, np.ndarray) or
            raw.shape != (32, 32, 3) or raw.dtype != np.uint8):
        raise ValueError("Expected a single observation and five aligned textures")
    pts = [pose.stats.locate(p, infer) for p in starts]
    states = np.stack([pose.stats.measurements(q) for q in pts])/pose.S
    center, support = pose.posterior(states, pose._proxy(raw, infer), model)
    frames = [pose.atlas._basis(q, s*pose.S) for q, s in zip(pts, states)]
    history = []
    for _ in range(8):
        idx, move, forecast = pose._request(center, support, states, model['response'], history)
        move = budget.constrain(move, states[idx]*pose.S)
        for _ in range(10):
            draft = pose.atlas._warp(starts[idx], frames[idx], move*pose.S)
            if draft is not None:
                break
            move *= .76
        if draft is None:
            raise ArithmeticError("Unstable velocity field")
        pic = render(draft)
        actual = pose.stats.measurements(pose.stats.locate(pic, infer))/pose.S
        step = dict(parent=idx+6, motion=move.tolist(), predicted=forecast.tolist(),
                    actual=actual.tolist())
        history.append(step)
        yield pic, {k: v[:] if isinstance(v, list) else v for k, v in step.items()}


def variants(raw, anchor, starts, model, infer):
    if not all(pose.BlockMeanCamera(16).contains(raw, p) for p in [anchor, *starts]):
        raise ValueError("Textures must reproduce the same block means")
    yield from motions(raw, starts, model, infer,
                       render=lambda draft: pose.project_face(raw, anchor, draft))


def predict(raw, bank, upsample, decode, prior, ridge, model, infer, *, high_recall=False):
    parents = list(pose.aperture.predict(raw, bank, upsample, decode))
    # Use the common, opening and lateral directions. Keep original
    # decodes for comparison and the same visibility gates as before.
    starts = list(gradient.variants(raw, parents, prior, ridge))[1:6]
    trials = [q for q, _ in variants(raw, parents[0], starts, model, infer)]
    pics = parents+trials
    selection = gradient.select(pics, infer)
    return [(LABELS[i], pics[i]) for i in selection['expanded' if high_recall else 'ids']]
