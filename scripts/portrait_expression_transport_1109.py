"""Single-exposure pairs with opposing head and expression motion."""
import cv2
import numpy as np


def basis(step):
    y, x = np.indices((512//step,)*2, dtype='f')*step+(step-1)/2
    x, y = x-256., y-280.
    depth = np.exp(-.5*((x/118)**2+(y/150)**2))-.72
    depth += .34*np.exp(-.5*((x/34)**2+((y-28)/41)**2))
    # Eyelid and lip separation relative to the local crease.
    def aperture(cx, cy, width):
        t = (y-cy)/13
        return t*np.exp(-.5*t*t-.5*((x-cx)/width)**4)
    lids = aperture(-63,-41,36)+aperture(63,-41,36)
    lips = aperture(0,91,53)
    zero = x*0
    return np.stack([np.stack(pair,-1) for pair in (
        (-y/100, x/100), (x/100,y/100), (depth,zero), (zero,depth),
        (zero,lids), (zero,lips))])


def bank():
    # Each motion and its reversal are assigned to different decoder outputs.
    rng = np.random.default_rng(1109)
    a = rng.normal(size=(64,6))
    a /= np.linalg.norm(a,axis=1,keepdims=True)
    a *= np.array([5,4,11,11,5,5])
    return np.vstack([np.zeros((1,6)), a, -a]).astype('f')


def coordinates(step):
    y, x = np.indices((512//step,)*2, dtype='f')
    return np.stack([x,y],-1)


def warp(img, grid):
    return cv2.remap(img, grid, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def search(raw, first, second, valid):
    if any(a.shape != (512,512,3) or a.dtype != np.uint8 for a in (raw,first,second)):
        raise ValueError('expected three aligned BGR8 portraits')
    if valid.shape != (512,512) or not np.isfinite(valid).all():
        raise ValueError('invalid support')
    step = 4
    grid = coordinates(step)
    mask = cv2.resize((valid >= .999).astype('f'), (128,128), interpolation=cv2.INTER_AREA)
    x,y = grid.transpose(2,0,1)
    keep = (mask == 1) & (abs(x-64)<32) & (abs(y-74)<28)
    if keep.sum() < 1500:
        raise ValueError('insufficient support')
    def reduce(pic):
        g = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
        return cv2.resize(g,(128,128),interpolation=cv2.INTER_AREA)
    def band(a):
        return cv2.GaussianBlur(a,(5,5),.8)-cv2.GaussianBlur(a,(15,15),3.)
    target = band(reduce(raw))[keep]
    a,b = reduce(first),reduce(second)
    modes = bank()
    fields = basis(step).reshape(6,-1)/step
    scores = []
    for p in modes:
        d = (p@fields).reshape(grid.shape)
        pred = band(.5*(warp(a,grid+d)+warp(b,grid-d)))[keep]
        error = np.sqrt((target-pred)**2+1.).mean()
        scores.append(float(error))
    return modes, np.array(scores)


def endpoints(first, second, p):
    if np.shape(p) != (6,) or not np.isfinite(p).all():
        raise ValueError('expected six finite coefficients')
    grid = coordinates(1)
    d = (np.asarray(p,'f')@basis(1).reshape(6,-1)).reshape(grid.shape)
    return warp(first,grid+d), warp(second,grid-d)