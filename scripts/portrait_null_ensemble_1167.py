"""Complementary contour modes for a single block-mean portrait observation."""
import cv2
import numpy as np
from portrait_feature_fidelity_1051 import camera_for

ROI = np.s_[128:448,64:448]


def support():
    y,x = np.indices((320,384),dtype='f')
    def window(c,w,h):
        return np.exp(-.5*(((x-192)/w)**4+((y-c)/h)**4))
    return np.maximum(window(104,118,39),window(242,84,37))


def band(x):
    x = x.astype('f')
    return x-cv2.GaussianBlur(x,(0,0),7.)


def prototypes(library, count=8):
    """Group normalized eye and mouth contours, retaining one real example per mode."""
    if (library.ndim!=3 or library.shape[1:]!=(320,384) or library.dtype!=np.uint8
            or not 1<=count<=len(library)):
        raise ValueError('invalid library or count')
    mask = support()
    x = np.stack([cv2.resize(band(pic)*mask,(64,54),interpolation=cv2.INTER_AREA)
                  for pic in library]).reshape(len(library),-1)
    x /= np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.)
    # Start from the most central face, then cover the remaining density.
    sim = x@x.T
    chosen = [int(sim.mean(1).argmax())]
    while len(chosen)<count:
        gain = np.maximum(sim-sim[:,chosen].max(1)[:,None],0).sum(0)
        gain[chosen] = -1
        chosen.append(int(gain.argmax()))
    for _ in range(6):
        labels = sim[:,chosen].argmax(1)
        labels[chosen] = np.arange(count)
        prev = chosen.copy()
        for k in range(count):
            ids = np.flatnonzero(labels==k)
            chosen[k] = int(ids[sim[np.ix_(ids,ids)].mean(1).argmax()])
        if prev==chosen:
            break
    return chosen


def alternatives(obs, anchor, templates):
    cam = camera_for(obs)
    if not cam.contains(obs,anchor) or templates.ndim!=3 or templates.shape[1:]!=(320,384):
        raise ValueError('invalid anchor or contour crops')
    strength = support()
    original = band(cv2.cvtColor(anchor[ROI],cv2.COLOR_BGR2GRAY))
    for template in templates:
        new = anchor.copy()
        delta = strength*(band(template)-original)
        new[ROI] = np.rint(new[ROI]+delta[...,None]).clip(0,255)
        yield cam.project_smooth(obs,new)