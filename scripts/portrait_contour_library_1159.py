"""Retrieve sub-cell contour hypotheses using only measured block intensities."""
import cv2
import numpy as np
from portrait_feature_fidelity_1051 import camera_for

# Coordinates in 32px observations, with eye and mouth windows aligned to cells.
REGIONS = ((8, 12, 8, 5), (16, 12, 8, 5), (11, 20, 10, 6))


def features(a):
    x = a.astype('f')
    x -= x.mean(axis=(-2, -1), keepdims=True)
    parts = [x, .85*np.diff(x, axis=-1), .85*np.diff(x, axis=-2)]
    f = np.concatenate([p.reshape(*x.shape[:-2], -1) for p in parts], -1)
    return f/np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1.)


def addresses(library, inputs, count):
    """Search ±8px in 4px steps, keeping only the best alignment per donor."""
    if (library.ndim != 3 or library.shape[1:] != (320,384) or library.dtype != np.uint8
            or not 1 <= count <= len(library) or not len(inputs)):
        raise ValueError('invalid dictionary or count')
    for obs in inputs:
        if obs.shape != (32,32,3) or obs.dtype != np.uint8:
            raise ValueError('expected BGR8 thumbnails')
    target = np.stack([cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in inputs])
    result = []
    steps = [(flip, dx, dy) for flip in (0,1) for dy in range(-8,9,4)
             for dx in range(-8,9,4)]
    # Each cell average is sampled at all offsets without interpolating the evidence.
    reduced = np.stack([cv2.boxFilter(x, cv2.CV_32F, (16,16))[::4,::4] for x in library])
    for x,y,w,h in REGIONS:
        query = features(target[:, y:y+h, x:x+w])
        best = np.full((len(inputs), len(library)), -np.inf, 'f')
        codes = np.zeros(best.shape, 'i')
        for k,(flip,dx,dy) in enumerate(steps):
            u = (16*x-64+8+dx)//4
            v = (16*y-128+8+dy)//4
            xx = u+4*np.arange(w)
            if flip:
                xx = 96-xx
            patch = reduced[:, v:v+4*h:4, :][:,:,xx]
            score = query @ features(patch).T - .0002*(dx**2+dy**2)
            codes[score>best] = k
            np.maximum(best, score, out=best)
        result.append([[(int(j), *steps[codes[i,j]]) for j in np.argsort(-row)[:count]]
                       for i,row in enumerate(best)])
    return list(zip(*result))


def transfer(obs, prior, library, addresses, strength):
    if not 0 <= strength <= 1 or len(addresses) != 3:
        raise ValueError('expected three shape codes and bounded strength')
    cam = camera_for(obs)
    draft = prior.copy()
    for (x,y,w,h),(index,flip,dx,dy) in zip(REGIONS, addresses):
        donor = library[index]
        if flip:
            donor = donor[:,::-1]
        u,v = x*16-64+dx, y*16-128+dy
        donor = donor[v:v+h*16,u:u+w*16].astype('f')
        crop = draft[16*y:16*(y+h),16*x:16*(x+w)]
        lum = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype('f')
        def detail(a):
            return a-cv2.GaussianBlur(a,(0,0),6.)
        # Match contrast using only the frequencies actually measured.
        def scale(a):
            return cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA).std()+4.
        gain = np.clip(scale(lum)/scale(donor),.55,1.7)
        yy,xx = np.indices(lum.shape,dtype='f')
        edge = np.minimum.reduce([yy,xx,h*16-1-yy,w*16-1-xx])
        mask = .5-.5*np.cos(np.pi*np.minimum(edge/15.,1.))
        delta = mask*strength*(gain*detail(donor)-detail(lum))
        crop[:] = np.rint(crop+delta[...,None]).clip(0,255)
    return cam.project_smooth(obs,draft)


def compose(obs, background, sources):
    """Decode an address in a Cartesian product without rendering the whole set."""
    if len(sources) != 3:
        raise ValueError('expected two eye regions and a mouth')
    cam = camera_for(obs)
    out = background.copy()
    for (x,y,w,h), source in zip(REGIONS,sources):
        region = np.s_[16*y:16*(y+h),16*x:16*(x+w)]
        if source.shape != out.shape or source.dtype != np.uint8:
            raise ValueError('invalid region source')
        out[region] = source[region]
    if not cam.contains(obs,out):
        raise ValueError('inconsistent observation')
    return out