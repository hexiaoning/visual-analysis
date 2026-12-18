"""Single-image feedback from disagreement between registered decoder branches."""
from itertools import combinations

import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera


def feedback(raw, guide, left, right):
    """Split disagreement about fine detail across eyes and mouth before decoding."""
    camera = BlockMeanCamera(16)
    if (not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or raw.shape != (32, 32, 3)
            or any(not isinstance(p, np.ndarray) or p.shape != (512, 512, 3)
                   or p.dtype != np.uint8 or not camera.contains(raw, p)
                   for p in (guide, left, right))):
        raise ValueError('One observation and three registered drafts required')

    # A signed, soft partition. Preserve both eyes together but avoid copying
    # the same branch across all features. Only change luminance at this stage.
    y, x = np.indices((512, 512), dtype=np.float32)
    face = np.clip(2.-((x-256.)/148.)**2-((y-280.)/155.)**2, 0., 1.)
    weight = face*np.tanh((284.-y)/32.)
    a, b = (cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f') for p in (left, right))
    delta = a-b
    band = cv2.GaussianBlur(delta, (0, 0), 1.15)-cv2.GaussianBlur(delta, (0, 0), 9.)
    rms = cv2.GaussianBlur(band*band, (0, 0), 13.)
    # Limit extrapolation in high-contrast regions and suppress small residuals.
    gain = np.minimum(1.8, 15./np.sqrt(25.+rms))
    change = weight*32.*np.tanh(gain*band/32.)
    base = .30*guide.astype('f')+.35*left.astype('f')+.35*right.astype('f')
    outputs = []
    for sign in (1., -1.):
        image = np.clip(np.rint(base+sign*change[..., None]), 0, 255).astype('u1')
        image = camera.project_smooth(raw, image)
        if not camera.contains(raw, image):
            raise ArithmeticError('Feedback violates observation')
        outputs.append(image)
    return outputs


def rerender(raw, drafts, decode, fit):
    """Two extra decoder calls, direct and registered forms of both outputs."""
    if len(drafts) != 7:
        raise ValueError('Expected seven primary proposals')
    a, b = feedback(raw, *drafts[2:5])
    first = decode(cv2.flip(a, 1))
    if not isinstance(first, np.ndarray) or first.shape != a.shape or first.dtype != np.uint8:
        raise ValueError('Bad decoder image')
    first = cv2.flip(first, 1)
    second = decode(b)
    if not isinstance(second, np.ndarray) or second.shape != b.shape or second.dtype != np.uint8:
        raise ValueError('Bad decoder image')
    camera = BlockMeanCamera(16)
    result = []
    for pic in (first, second):
        for frame in (pic, fit.register(raw, pic)[0]):
            new = camera.project_smooth(raw, frame)
            if not camera.contains(raw, new):
                raise ArithmeticError('Replay mismatch')
            result.append(new)
    return result


def selections(graph, distances, cover):
    """Compare full re-selection and an extension retaining all previous outputs."""
    from portrait_compatible_cover import _graph

    edges, eligible = _graph(graph)
    if len(edges) != 27:
        raise ValueError('Expected 23 originals and four feedback proposals')
    costs = np.asarray(distances, float)
    joint = cover.select(graph, costs)
    original = cover.select(dict(edges=edges[:23, :23].tolist(),
                                 diagnostics=graph['diagnostics'][:23]), costs[:23, :23])
    keep = original['ids']
    options = [i for i in range(23, 27) if eligible[i] and edges[i, keep].all()]

    def rank(ids):
        gap = costs[eligible][:, keep+list(ids)].min(1)
        return -len(ids), gap.max(), gap.mean(), ids

    extra = min((s for n in range(len(options)+1) for s in combinations(options, n)
                 if all(edges[i, j] for i, j in combinations(s, 2))), key=rank)
    return dict(whole=keep, extended=keep+list(extra), joint=joint['ids'])


def with_feedback(graph, distances):
    """Require one admissible second-pass view and minimize worst omission.

    Cardinality is a tie breaker here. A new view may replace several visually
    redundant older views. No pair is exempt from the mutual visibility gate.
    """
    from portrait_compatible_cover import _graph, maximal

    _, allowed = _graph(graph)
    cost = np.asarray(distances, dtype=float)
    if (len(allowed) != 27 or cost.shape != (27, 27) or not np.isfinite(cost).all()
            or cost.min() < 0 or cost.diagonal().any() or not np.array_equal(cost, cost.T)):
        raise ValueError('Expected 27 proposals with symmetric distances')
    require = allowed[23:].any()
    def rank(ids):
        nearest = cost[allowed][:, ids].min(1)
        return nearest.max(), nearest.mean(), -len(ids), ids

    return list(min((ids for ids in maximal(graph) if not require or ids[-1] >= 23), key=rank))


def predict(raw, upsample, decode, fit, infer, cover, *, policy='extended'):
    """One aligned 32px input. Return pixel-replay-consistent distinct proposals."""
    from portrait_cell_fit import proposals, NAMES
    from portrait_expression_sampler import graph
    from portrait_lid_modes import alternatives
    from portrait_shape_statistics import locate
    from portrait_appearance_radius import pairwise
    from portrait_texture_alignment import descriptors

    if not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or raw.shape != (32, 32, 3):
        raise ValueError('Expected one 32px BGR8 observation')
    drafts, info, diagnostics = proposals(raw, upsample, decode, fit, infer)
    pics = list(drafts)
    for j in (3, 4):
        pics.extend(alternatives(raw, drafts[j], info['points'][j]))
    pics.extend(rerender(raw, drafts, decode, fit))
    marks = list(np.float32(info['points']))+[locate(p, infer) for p in pics[7:]]
    states, record = graph(pics, marks)
    distances = pairwise(states, np.stack([descriptors(p) for p in pics]))
    groups = selections(record, distances, cover)
    groups['required'] = with_feedback(record, distances)
    if policy not in groups:
        raise ValueError('Unknown representative selection policy')
    ids = groups[policy]
    names = list(NAMES)+[f'{s}-{i+1}' for s in ('motion', 'mirror-motion') for i in range(8)]
    names.extend(('feedback-a', 'feedback-a-fit', 'feedback-b', 'feedback-b-fit'))
    return [(names[i], pics[i]) for i in ids], dict(**record, fit=diagnostics, groups=groups, ids=ids)
