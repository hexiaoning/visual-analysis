"""Single aligned screen capture to replay-checked candidate gallery.

The proposal runner takes only a 32px observation and returns the same
(selected label/image pairs, full graph) as portrait_exterior_support.predict.
No previously restored image, gallery, or external reference is required.
"""
import numpy as np

import portrait_glare_hypotheses as glare
from portrait_joint_envelopes import CAMERA
from portrait_screen_gallery import choose
from portrait_screen_hypotheses import _check


def prepare(capture):
    _check(capture)
    observed = glare.degrid(capture)
    red = dict(glare.diffuse_guides(observed))
    tag = 'matte' if 'matte' in red else 'balanced'
    guide = red[tag] if tag in red else dict(glare.guides(observed))[tag]
    return observed, CAMERA.forward(guide), tag


def predict(capture, generate, infer):
    observed, thumbnail, tag = prepare(capture)
    selected, record = generate(thumbnail.copy())
    ids = list(record['ids'])
    quality = np.asarray([d['eligible'] for d in record['diagnostics']])
    edges = np.asarray(record['edges'])
    if (not 1 <= len(selected) == len(ids) <= 160 or len(set(ids)) != len(ids)
            or quality.ndim != 1 or quality.dtype != bool
            or any(type(i) is not int or not 0 <= i < len(quality) or not quality[i] for i in ids)
            or edges.shape != (len(quality), len(quality)) or edges.dtype != bool
            or edges.diagonal().any() or not np.array_equal(edges.T, edges)):
        raise ValueError('Inconsistent candidate graph')
    proposals = [image for _, image in selected]
    for q in proposals:
        _check(q)
        if not CAMERA.contains(thumbnail, q):
            raise ValueError('Unrelated thumbnail')
    # Estimate the reference for local contrast from this capture's own
    # decodes. Only the later replay/diversity checks may admit outputs.
    render = glare.shadow_render if tag == 'matte' else glare.decorate
    pool = []
    direct = []
    for i, pic in enumerate(proposals):
        rendered = render(observed, pic)
        score, _ = glare.score(observed, rendered)
        rank = score['mean']*score['correlation']
        if not np.isfinite(rank):
            raise ValueError('Invalid replay')
        direct.append(score)
        pool.append((bool(glare.plausible(score)), rank, -i, rendered))
    _, _, neg, anchor = max(pool, key=lambda a: a[:3])
    index = -neg
    compact = dict(edges=edges[np.ix_(ids, ids)], diagnostics=[dict(eligible=True) for _ in ids])
    gallery, notes = choose(observed, anchor, proposals, compact, infer, direct[index]['mean']-.035,
                            shadow=tag == 'matte')
    # Source indices in choose are local to the compact proposal list.
    notes.update(sources=ids, anchor=ids[index], direct=direct, guide=tag)
    output = [(face, replay, dict(meta, source=ids[meta['source']])) for face, replay, meta in gallery]
    return output, notes
