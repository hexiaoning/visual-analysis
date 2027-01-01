"""PCFlow conditioning from two independent single-frame restoration passes."""
import cv2
import numpy as np

from portrait_camera_979 import condition, pixels


def guide(clean, first, second):
    """Inject common prior structure, suppress unsupported fine details."""
    for p in (clean, first, second):
        if p.shape != (512, 512, 3) or p.dtype != np.uint8:
            raise ValueError("Expected aligned 512px BGR crops")

    def blur(x, s):
        return cv2.GaussianBlur(x, (0, 0), s)

    a, b = [p.astype('f') for p in (first, second)]
    base = condition(clean, False).astype('f')
    u, v = [(blur(p, 1.4)-blur(p, 8.)).mean(2) for p in (a, b)]
    common = np.clip(2.*blur(u*v, 5.)/(blur(u*u+v*v, 5.)+4.), 0., 1.)
    delta = blur((a+b)*.5-base, 1.4)
    return pixels(base+.82*common[..., None]*(delta-blur(delta, 12.)))


def flow_pair(clean, first, second, predict):
    direct = predict(condition(clean, False))
    guided = cv2.flip(predict(cv2.flip(guide(clean, first, second), 1)), 1)
    return direct, guided


def supplement(pics, clean, baseline, detect):
    """Preserve accepted predictions. Test each additional flow against all survivors."""
    from portrait_echo_1008 import fit
    from portrait_guided_phase import edge_strength
    from portrait_retain_anchor import distinct_views

    if pics.shape != (6, 512, 512, 3) or pics.dtype != np.uint8:
        raise ValueError("Expected observation, anchor, two baseline slots and two flows")
    ids = list(baseline)
    if ids not in ([1], [2], [2, 3]):
        raise ValueError("Unexpected baseline slots")
    records = [fit(clean, p) for p in pics]
    edge = [float(edge_strength(p)) for p in pics]
    detections = [float(detect(p)) for p in pics[4:]]
    distinct = distinct_views(pics, clean)
    for j in sorted((4, 5), key=lambda i: -records[i]['eye']):
        if (detections[j-4] >= .32 and records[j]['eye'] >= .55
                and records[j]['train'] >= .55 and edge[j] >= edge[1]
                and all(distinct(j, k) for k in ids if k != 1)):
            if ids == [1]:
                ids.clear()
            ids.append(j)
    return dict(ids=ids, edge=edge, detections=detections, replay=records,
                fit=[v['eye'] for v in records])