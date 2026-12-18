"""Limit coupled brow and lid displacement when sampling shape hypotheses."""
import numpy as np

import portrait_shape_posterior as joint
from portrait_phase_correction import project_face

LABELS = joint.LABELS


def constrain(motion, state):
    """Use a common budget, tightened when the brow is close to the eyelids."""
    move = np.array(motion, dtype=float, copy=True)
    values = np.asarray(state, float)
    if (move.shape != (6,) or values.shape != (6,) or not np.isfinite(move).all()
            or not np.isfinite(values).all()):
        raise ValueError('Expected six finite displacements and measurements')
    height, gap = values[:2]
    # The vertical brow taper overlaps the eyelid field on low brows.
    height = max(3., height)
    lid = min(3., .145*height)
    brow = min(5., .35*height, .32*max(4., gap-.5*height))
    use = np.linalg.norm(move[:2]*joint.S[:2]/[lid, brow])
    move[:2] /= max(1., use)
    return move


def revise(raw, parents, trials, plans, infer):
    """Re-render excessive eye motions from their own unwarped parent."""
    if (len(parents) != 5 or len(plans) != 8 or len(trials) != 8 or
            np.shape(raw) != (32, 32, 3) or
            not all(joint.BlockMeanCamera(16).contains(raw, pic)
                    for pic in [*parents, *trials])):
        raise ValueError('Expected five decodes and eight proposals of the same observation')
    points = [joint.stats.locate(p, infer) for p in parents]
    for trial, meta in zip(trials, plans):
        idx = meta['parent']
        if type(idx) is not int or not 0 <= idx < len(parents):
            raise ValueError('Invalid parent')
        state = joint.stats.measurements(points[idx])
        move = constrain(meta['motion'], state)
        if np.array_equal(move, meta['motion']):
            yield trial, dict(meta, revised=False)
            continue
        basis = joint.atlas._basis(points[idx], state)
        for _ in range(10):
            draft = joint.atlas._warp(parents[idx], basis, move*joint.S)
            if draft is not None:
                break
            move *= .8
        if draft is None:
            raise ArithmeticError('Unstable deformation')
        pic = project_face(raw, parents[0], draft)
        actual = joint.stats.measurements(joint.stats.locate(pic, infer))/joint.S
        yield pic, dict(parent=idx, motion=move.tolist(), revised=True, actual=actual.tolist(),
                        center=meta['center'])


def variants(raw, parents, model, infer):
    trials, plans = zip(*joint.variants(raw, parents, model, infer))
    yield from revise(raw, parents, trials, plans, infer)


def predict(raw, bank, upsample, decode, model, infer):
    parents = list(joint.aperture.predict(raw, bank, upsample, decode))
    pics = parents+[q for q, _ in variants(raw, parents, model, infer)]
    return [(LABELS[j], pics[j]) for j in joint.select(raw, pics, model, infer)['ids']]
