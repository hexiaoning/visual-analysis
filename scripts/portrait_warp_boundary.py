"""Taper unavailable pixels of a pose-normalized decoder to a measured guide."""
import cv2
import numpy as np

import portrait_joint_views as joint
from portrait_preimage import BlockMeanCamera


def zoom(guide, decode):
    affine = cv2.getRotationMatrix2D((255.5, 272.), -2.5, 1.09)
    affine[:, 2] += [4.5, -3.5]

    def warp(p, transform):
        return cv2.warpAffine(p, transform, (512, 512), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT_101)
    enlarged = warp(guide, affine)
    return warp(decode(enlarged), cv2.invertAffineTransform(affine)), affine


def blend(draft, guide, transform):
    """Do not trust the inverse warp beyond the support of its cubic kernel."""
    if (any(not isinstance(pic, np.ndarray) or pic.dtype != np.uint8
            or pic.shape != (512, 512, 3) for pic in (draft, guide))
            or np.shape(transform) != (2, 3) or not np.isfinite(transform).all()):
        raise ValueError('Expected a 2x3 affine transform and two BGR8 images')
    y, x = np.indices((512, 512), dtype='f')
    a, b = np.asarray(transform, 'f')
    u = a[0]*x+a[1]*y+a[2]
    v = b[0]*x+b[1]*y+b[2]
    edge = np.minimum(np.minimum(u, v), np.minimum(511.-u, 511.-v))
    t = np.clip((edge-2.)/22., 0., 1.)
    alpha = (t*t*(3.-2.*t))[..., None]
    return np.rint(guide+alpha*(draft.astype('f')-guide)).astype('u1'), edge


def boundary(raw, guide, decode):
    camera = BlockMeanCamera(16)
    if not camera.contains(raw, guide):
        raise ValueError('Guide must replay the observation')
    old, transform = zoom(guide, decode)
    new, edge = blend(old, guide, transform)
    interior = edge.reshape(32, 16, 32, 16).min(axis=(1, 3)) >= 24.
    delta = camera.forward(old).astype('f')-raw
    adjusted = camera.forward(new).astype('f')-raw
    if not np.array_equal(delta[interior], adjusted[interior]):
        raise ArithmeticError('Changed measured interior')
    fraction = (delta[~interior]**2).sum(dtype=float)/max(1., (delta**2).sum(dtype=float))
    info = dict(old=float(np.sqrt(np.mean(delta**2))),
                new=float(np.sqrt(np.mean(adjusted**2))),
                interior=float(np.sqrt(np.mean(delta[interior]**2))),
                outside=int((~interior).sum()), fraction=float(fraction))
    result = camera.project_smooth(raw, new)
    if not camera.contains(raw, result):
        raise ArithmeticError('Invalid replay')
    return result, info, old


def views(raw, detail, decode):
    from portrait_detail_branches import restore
    if not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or raw.shape != (32, 32, 3):
        raise ValueError('Expected one 32px area observation')
    first = joint.views(raw, detail, decode)
    yield next(first)
    yield next(first)
    corrected, info, _ = boundary(raw, restore(raw, detail), decode)
    yield corrected, info['new']


def predict(raw, detail, decode, model, infer, budget=5):
    decoded = list(views(raw, detail, decode))
    rows = list(joint.expand(raw, decoded, model, infer))
    rows.extend(joint.supplement(raw, decoded, infer))
    ids, _, _, _ = joint.select(rows, [c for _, c in decoded], model, infer, budget)
    return [(j, rows[j][0]) for j in ids]


def screen_views(raw, detail, decode):
    """Keep screen lighting separate from the synthetic replay model."""
    import portrait_glare_hypotheses as glare
    from portrait_screen_hypotheses import _check
    from portrait_detail_branches import restore

    _check(raw)
    obs = glare.degrid(raw)
    base = dict(glare.diffuse_guides(obs)).get('matte')
    if base is None:
        base = dict(glare.guides(obs))['diffuse']
    x = BlockMeanCamera(16).forward(base)
    standard = joint.drafts(x, detail, decode)
    for j in range(2):
        yield f'view{j}', glare.decorate(obs, next(standard))
    guide = restore(x, detail)
    old, transform = zoom(guide, decode)
    corrected, _ = blend(old, guide, transform)
    yield 'view2', glare.decorate(obs, corrected)


def screen_predict(raw, velocity, detail, decode, model, infer):
    import portrait_haar_flow as haar

    current = haar.screen_predict(raw, velocity, detail, decode, infer)
    if not current or len(current) >= 5:
        return current
    rows, ids, _ = joint.screen_pool(raw, current, model, infer,
                                    additional=screen_views(raw, detail, decode))
    return [rows[i] for i in ids]
