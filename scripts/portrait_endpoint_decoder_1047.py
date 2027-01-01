"""Decode motion-supported facial regions without changing unrelated pixels."""
import cv2
import numpy as np

from portrait_covering_1046 import covering
from portrait_motion_dictionary_1047 import gray, regions, smooth


def endpoints(raw, anchor, hypotheses, decode):
    if hypotheses.shape != (4,512,512,3) or hypotheses.dtype != np.uint8:
        raise ValueError('expected four exposure hypotheses')
    base = gray(anchor)
    masks = regions(512)
    changes = np.stack([smooth(gray(x)-base, 2.) for x in hypotheses])
    weights = masks.max(0)
    differences = changes[:,None]-changes[None]
    dist = np.mean(differences**2*weights, axis=(2,3))
    i,j = np.unravel_index(np.argmax(dist),dist.shape)
    if dist[i,j] < .1:
        return np.stack([anchor,anchor])
    # The same feathered support applies to both ends. Resolve shape using
    # each endpoint's own decoder response, keeping the rest of the crop.
    level = np.sqrt(smooth(differences[i,j]**2, 9.))
    mask = (np.minimum(weights*1.7,1.)*np.clip((level-1.)/5.,0.,1.))[...,None]
    mask *= 1.-covering(raw)[...,None]
    frames = []
    for k in (i,j):
        x = hypotheses[k]
        small = cv2.resize(x,(144,144),interpolation=cv2.INTER_AREA)
        source = cv2.resize(small,(512,512),interpolation=cv2.INTER_CUBIC)
        prediction = decode(source)
        gray(prediction)
        delta = prediction.astype('f')-x
        detail = delta-.85*smooth(delta,10.)
        corrected = x.astype('f')+.85*detail
        out = anchor + mask*(corrected-anchor)
        frames.append(np.clip(np.rint(out),0,255).astype('uint8'))
    return np.stack(frames)

def extend_verified(raw, anchors, library, decode, calibration, detect):
    """Screen both decoded ends against all pre-existing accepted images."""
    from portrait_contour_969 import screen_route
    from portrait_motion_dictionary_1047 import render, verified_path
    from portrait_exposure_replay_1038 import screen
    if not 1 <= len(anchors) <= 3:
        raise ValueError('expected one to three initial hypotheses')
    clean = screen_route(raw)[0]
    path, info = verified_path(clean, anchors[0], library)
    motion = render(clean, anchors[0], path)
    weight = covering(raw)[...,None]
    motion = np.rint(motion*(1.-weight)+anchors[0]*weight).astype(np.uint8)
    extra = endpoints(raw, anchors[0], motion, decode)
    pics = np.concatenate([anchors,extra])
    rec = screen(raw,pics,calibration,detect,shape_cutoff=.16)
    old = list(range(len(anchors)))
    links = rec['links']
    allowed = [j for j in range(len(old),len(pics)) if all((k,j) in links for k in old)]
    if len(allowed) == 2 and tuple(allowed) not in links:
        allowed = [max(allowed,key=lambda j:rec['rows'][j]['eye']+rec['rows'][j]['train'])]
    rec['ids'] = old+allowed
    return pics, dict(rec, motion=info)