"""Sensor-phase regression for horizontal 4x16 integration. Research only."""
import cv2
import numpy as np

from portrait_strip_camera_1119 import observe, project


def features(obs):
    """Classify samples by the direction and coherence of the local structure tensor."""
    if obs.shape != (128,32,3) or obs.dtype != np.uint8:
        raise ValueError('expected strip camera observation')
    y = cv2.cvtColor(obs.astype('f'), cv2.COLOR_BGR2GRAY)
    dx = cv2.Sobel(y, -1, 1, 0, scale=1/32.)
    dy = cv2.Sobel(y, -1, 0, 1, scale=1/8.)
    tensor = np.stack([dx*dx-dy*dy, 2*dx*dy, dx*dx+dy*dy], axis=-1)
    a,b,m = cv2.split(cv2.GaussianBlur(tensor, (3,7), .7, sigmaY=1.4))
    angle = np.rint(np.arctan2(b,a)*(8/np.pi)).astype(int) % 16
    group = np.where(np.hypot(a,b) < .45*(m+.25), 16, angle)
    neighborhoods = np.lib.stride_tricks.sliding_window_view(np.pad(y, ((4,4),(2,2)), 'reflect'), (9,5))
    delta = neighborhoods.reshape(-1,45)-y.reshape(-1,1)
    return np.delete(delta,22,axis=1),group.ravel()


def train(images):
    """Fit within-footprint luma offsets. Accumulate moments, not training patches."""
    xx = np.zeros((17,44,44))
    xy = np.zeros((17,44,64))
    counts = np.zeros(17, dtype=int)
    for image in images:
        x,g = features(observe(image))
        luma = cv2.cvtColor(image.astype('f'), cv2.COLOR_BGR2GRAY)
        t = luma.reshape(128,4,32,16).transpose(0,2,1,3).reshape(-1,64)
        y = t-t.mean(axis=1,keepdims=True)
        for k in np.unique(g):
            use = g == k
            a = x[use].astype(float)
            xx[k] += a.T@a
            xy[k] += a.T@y[use]
            counts[k] += len(a)
    if not counts.sum():
        raise ValueError('empty training set')
    # Shrink sparse orientation classes towards the global fit.
    xx += .002*xx.sum(axis=0)
    xy += .002*xy.sum(axis=0)
    penalty = (counts+.002*counts.sum())[:,None,None]*np.eye(44)
    return np.linalg.solve(xx+penalty, xy).astype('f'), counts


def estimate(obs, model):
    if model.shape != (17,44,64) or not np.isfinite(model).all():
        raise ValueError('invalid regression bank')
    x,g = features(obs)
    offsets = np.empty((len(g),64),'f')
    for k in np.unique(g):
        active = g == k
        offsets[active] = x[active]@model[k]
    y = offsets.reshape(128,32,4,16).transpose(0,2,1,3).reshape(512,512)
    y += cv2.cvtColor(obs.astype('f'),cv2.COLOR_BGR2GRAY).repeat(4,0).repeat(16,1)
    return y


def render(obs, priors, model):
    """Retain donor shape alternatives while replacing uncertain short-scale texture."""
    if (priors.shape != (5,512,512,3) or priors.dtype != np.uint8 or
            not np.array_equal(observe(priors[0]),obs)):
        raise ValueError('inconsistent donors')
    y = estimate(obs, model)
    pooled = priors[1:].mean(axis=0,dtype='f')
    def low(x,s):
        return cv2.GaussianBlur(x,(0,0),s)
    def gray(x):
        return cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
    # Only transfer local innovations. The long-axis location of a feature
    # is ambiguous and should remain different across donor families.
    out = []
    for pair in (priors[1:3],priors[3:]):
        shape = pair.mean(axis=0,dtype='f')
        center = pooled+low(shape-pooled,2.)
        residual = y-gray(center)
        fine = residual-low(residual,1.25)
        for strength in (.35,.7):
            out.append(project(obs,center+strength*fine[...,None]))
    return np.stack(out)

def patch_power(a):
    """RMS per 32px region on a regular grid."""
    if a.shape != (512,512):
        raise ValueError('expected 512x512 field')
    return np.sqrt(cv2.resize(a*a,(16,16),interpolation=cv2.INTER_AREA)+.04)


def predictors(obs):
    x = cv2.cvtColor(obs.astype('f'),cv2.COLOR_BGR2GRAY)
    layers = [np.ones((16,16),'f'),cv2.resize(x,(16,16),interpolation=cv2.INTER_AREA)/255.]
    for axis in (0,1):
        for degree in (1,2):
            diff = np.diff(x,n=degree,axis=axis,append=np.take(x,[-1]*degree,axis=axis))
            power = cv2.resize(diff*diff,(16,16),interpolation=cv2.INTER_AREA)
            layers.append(np.log1p(power))
    return np.stack(layers,-1).reshape(-1,len(layers))


def fit_power(images):
    from portrait_conditional_detail import pyramid
    xx = np.eye(6)
    xy = np.zeros((6,2))
    count = 0
    for image in images:
        x = predictors(observe(image)).astype(float)
        y = np.stack([np.log(patch_power(a)).ravel() for a in pyramid(image)[:2]],1)
        xx += x.T@x
        xy += x.T@y
        count += 1
    if not count:
        raise ValueError('empty power calibration')
    return np.linalg.solve(xx,xy).astype('f')


def adapt(obs, frames, weights):
    """Blend against the estimated band energy, without using a reference at inference."""
    from portrait_conditional_detail import pyramid
    if (weights.shape != (6,2) or not np.isfinite(weights).all() or
            frames.shape != (4,512,512,3) or frames.dtype != np.uint8):
        raise ValueError('invalid energy calibration or frames')
    target = np.exp((predictors(obs)@weights).clip(-2.,3.)).reshape(16,16,2)
    outputs = []
    for pic in frames:
        if not np.array_equal(observe(pic),obs):
            raise ValueError('unrelated observation')
        x = pic.astype('f')
        for level,band in enumerate(pyramid(pic)[:2]):
            ratio = (target[:,:,level]/patch_power(band)).clip(.75,2.25)
            gain = cv2.resize(ratio-1.,(512,512),interpolation=cv2.INTER_LINEAR)
            x += (gain*band)[...,None]
        outputs.append(project(obs,x))
    return np.stack(outputs)

def alternatives(obs, calibrated):
    """Probe opposing local widths, using only the aligned sensor grid."""
    from portrait_scale_residual import REGIONS
    if calibrated.shape != (4,512,512,3) or calibrated.dtype != np.uint8:
        raise ValueError('expected four calibrated candidates')
    if not all(np.array_equal(observe(q),obs) for q in calibrated):
        raise ValueError('mismatched input')
    y,x = np.indices((512,512),dtype='f')
    change = np.zeros_like(x)
    for j,(u,v) in enumerate(REGIONS):
        width = [39.,39.,31.,50.][j]
        taper = np.exp(-.5*(((x-u)/width)**4+((y-v)/32.)**4))
        change += (1 if j<2 else -1)*taper*(x-u)/width
    views = [calibrated[0],calibrated[2]]
    for pic in views[:2]:
        for sign in (-1,1):
            warped = cv2.remap(pic,x+sign*8.*change,y,cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REFLECT101)
            views.append(project(obs,warped))
    return np.stack(views)