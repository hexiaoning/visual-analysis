"""Single-view research selector. Never supply reference frames to the assessor."""
import cv2
import numpy as np


def detail_views(raw, donor):
    """Transport decoder detail at coarse scale, preserving observed illumination."""
    if any(x.shape != (512, 512, 3) or x.dtype != np.uint8 for x in (raw, donor)):
        raise ValueError('expected aligned BGR bytes')

    def small(x):
        return cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (128, 128),
                          interpolation=cv2.INTER_AREA)

    def smooth(x, sigma):
        return cv2.GaussianBlur(x, (0, 0), sigma)

    def byte(x):
        return np.clip(np.rint(x), 0, 255).astype(np.uint8)

    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    shift = flow.calc(small(raw), small(donor), None)
    delta = cv2.resize(smooth(shift, 2), (512, 512)) * 4
    delta *= np.minimum(1., 12 / np.maximum(np.linalg.norm(delta, axis=2, keepdims=True), 1))
    grid = np.indices((512, 512), dtype=np.float32)[::-1].transpose(1, 2, 0)
    moved = cv2.remap(donor, grid + delta, None, cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
    observed = raw.astype(np.float32)
    residual = observed - moved
    # Preserve fine decoder edges while varying the width of the observed band.
    return np.stack([donor, byte(moved + smooth(residual, 12)),
                     byte(moved + smooth(residual, 5)),
                     byte(moved + smooth(residual, 2.5))])


def choose(report, families, support, *, alignment_score, prefer_detail=True):
    """One decoder interpretation at most. Require pairwise layout differences."""
    from portrait_display_probes_1115 import select
    if len(support) != 4 or not np.isfinite(support).all() or min(support) < .5:
        return []
    if not np.isfinite(alignment_score) or alignment_score < .4:
        return []
    rows = report['rows']
    if len(rows) != len(families):
        raise ValueError('missing family')
    edges = {tuple(sorted(e)) for e in report['links']}
    eligible = [i for i, row in enumerate(rows) if select([row], [])]
    chosen = []
    for family in ('previous', 'local', 'decoder'):
        ids = [i for i in eligible if families[i] == family]
        if family == 'decoder' and prefer_detail:
            # Ordered from full decoder detail to strongest observation correction.
            # Once replay is good, avoid rewarding a return to input blur.
            ids.sort(key=lambda i: (rows[i]['match'] < .92 or rows[i]['feature'] < .45,
                                    i))
        elif family != 'previous':
            ids.sort(key=lambda i: rows[i]['match'] + rows[i]['feature'] +
                     .25 * np.tanh(rows[i]['clarity'] / 2), reverse=True)
        for i in ids:
            if all(tuple(sorted((i, j))) in edges for j in chosen):
                chosen.append(i)
                if family != 'previous':
                    break
    return chosen