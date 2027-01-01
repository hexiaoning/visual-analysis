"""Optional single-crop reranking of visually redundant proposals."""
from math import isfinite


def rerank(selection, slots):
    """Compare symmetric edge ratios only when both replay regions agree."""
    if selection['ids'] != [0] or selection['distinct'] or 1 in slots:
        return selection
    floor = selection['floor']
    first, second = selection['edge']
    a, b = selection['replay']
    scores = (floor, first, second, selection['detect'][1],
              a['eye'], a['train'], b['eye'], b['train'])
    if not all(map(isfinite, scores)) or min(floor, first, second) <= 0:
        return selection
    if selection['detect'][1] < .32 or min(b['eye'], b['train']) < .55:
        return selection
    if min(second/floor, floor/second) < min(first/floor, floor/first):
        return selection
    if b['eye'] * b['train'] <= a['eye'] * a['train']:
        return selection
    return dict(selection, ids=[1], original_eligible=selection['eligible'],
                eligible=[selection['eligible'][0], True])


def infer_balanced(*args, **kwargs):
    from portrait_single_frame_1015 import infer_crop
    images, report = infer_crop(*args, **kwargs)
    selected = rerank(report['selection'], report['slots'])
    return images, dict(report, ids=selected['ids'], selection=selected)