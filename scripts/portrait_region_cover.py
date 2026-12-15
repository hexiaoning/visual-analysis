"""Propose whole faces from combinations of local hypotheses for one observation."""
from itertools import product

import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_posterior_cover as cover
import portrait_residual_modes as modes


def _separate(response, side):
    """The same draws as the whole-face estimate, retaining the regional terms."""
    spread = np.asarray(cover.SPREAD[side], np.float32)
    scaled = response[:, 1:]*spread[:, None, None]
    coords = np.random.default_rng(633).standard_normal((512, *scaled.shape[:2]), dtype=np.float32)
    changes = np.stack([coords[:, i]@scaled[i] for i in range(len(response))])
    return response[:, :1]+np.concatenate((changes, -changes), axis=1)


def recipes(zones, eligible):
    """Greedily minimize mean and tail regret, simulating at most ten cubed combinations."""
    if (zones.ndim != 3 or zones.shape[0] != 3 or not zones.shape[1]
            or not 1 <= zones.shape[2] <= 10 or not np.isfinite(zones).all()
            or not eligible or eligible[0] != 0 or len(set(eligible)) != len(eligible)
            or not all(i in range(zones.shape[2]) for i in eligible)):
        raise ValueError("Expected three sets of regional responses including the center")
    choices = [idx for idx in product(eligible, repeat=3) if len(set(idx)) > 1]
    if not choices:
        return []
    target = zones[:, :, eligible].max(axis=2).mean(axis=0)
    best = zones[:, :, 0].mean(axis=0)
    output = []
    # A joint choice is evaluated against every draw. Three separate zone
    # scores never count as a match unless a single image realizes them.
    for _ in range(2):
        risk = cover.loss(target-best)
        selected = None
        for recipe in choices:
            alt = (zones[0, :, recipe[0]]+zones[1, :, recipe[1]]+zones[2, :, recipe[2]])/3.
            value = cover.loss(target-np.maximum(best, alt))
            if value < risk:
                risk, selected, update = value, recipe, alt
        if selected is None:
            break
        best = np.maximum(best, update)
        output.append(selected)
        choices.remove(selected)
    return output


def compose(raw, pictures, recipe):
    """Blend only inside the facial region. Fix complete blocks outside that area."""
    side = joint._side(raw)
    if len(recipe) != 3 or any(k not in range(len(pictures)) for k in recipe):
        raise ValueError("Expected one source per face region")
    camera = joint.BlockMeanCamera(512//side)
    if not all(camera.contains(raw, pictures[k]) for k in {0, *recipe}):
        raise ValueError("Each source must replay the same observation")
    base = pictures[0]
    # All boundaries are multiples of the largest sensor block (32).
    roi = np.s_[160:448, 64:448]
    y, x = np.mgrid[160:448, 64:448]
    weights = []
    for t, b, l, r in modes.ZONES:
        margin = np.minimum.reduce([y-4*t, 4*b-y, x-4*l, 4*r-x])
        fade = np.clip((margin+12.)/28., 0., 1.)
        weights.append(np.float32(fade*fade*(3.-2.*fade)))
    total = np.maximum(1., sum(weights))
    reference = np.float32(base[roi])
    view = reference.copy()
    for weight, key in zip(weights, recipe):
        if key:
            view += (weight/total)[..., None]*(np.float32(pictures[key][roi])-reference)
    proposal = base.copy()
    proposal[roi] = np.uint8(np.clip(np.rint(view), 0., 255.))
    result = base.copy()
    result[roi] = camera.project_smooth(raw, proposal)[roi]
    if not camera.contains(raw, result):
        raise ArithmeticError("Composite changed the camera observation")
    return result


def propose(raw, preview, pictures, errors, model):
    """Render at most two additional candidates. All contributing branches must pass."""
    side = joint._side(raw)
    if (len(pictures) != len(errors) or not 1 <= len(pictures) <= 10
            or not all(np.isfinite(v) and v >= 0. for v in errors)
            or not joint.BlockMeanCamera(128//side).contains(raw, preview)):
        raise ValueError("Expected one consistent preview and up to ten finite errors")
    eligible = [i for i, err in enumerate(errors) if err**2 <= 2.*errors[0]**2]
    prediction = cover.responses(preview, pictures, model)
    specs = recipes(_separate(prediction, side), eligible)
    return [(spec, compose(raw, pictures, spec)) for spec in specs]
