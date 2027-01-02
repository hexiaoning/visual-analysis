"""Fit image-specific motion inverse filters on a synthetic exposure of a prior."""
import cv2
import numpy as np

from portrait_display_probes_1115 import gray, byte
from portrait_shutter_consistency_1118 import estimate


def sample(y, velocity, t):
    x,h = velocity*t
    return cv2.warpAffine(y,np.float32([[1,0,x],[0,1,h]]),(y.shape[1],y.shape[0]),
                          flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT101)


def exposure(y, velocity):
    return sum(sample(y,velocity,t/7.) for t in range(-3,4))/7.


def design(y, velocity):
    # Symmetric and odd responses at fractional exposure lags. Suppress DC.
    channels = []
    for step in (.5,1.,1.5,2.,2.5,3.,4.,5.,6.,7.,9.,10.,12.):
        a = sample(y,velocity,step/7.)
        b = sample(y,velocity,-step/7.)
        channels.extend([.5*(a+b)-y,.5*(a-b)])
    for sigma in (.7,1.4,2.8):
        channels.append(y-cv2.GaussianBlur(y,(0,0),sigma))
    return np.stack(channels,-1)


def infer(measured, donor, velocity, mask):
    """Self-calibrate on a generated sharp example with a small motion uncertainty."""
    v = np.asarray(velocity,dtype='f')
    if (measured.ndim!=2 or donor.shape!=measured.shape or mask.shape!=measured.shape
            or v.shape!=(2,) or not np.isfinite(v).all() or np.linalg.norm(v)>80
            or measured.dtype!=np.float32 or donor.dtype!=np.float32
            or not np.isfinite([measured,donor,mask]).all()):
        raise ValueError('invalid sensor input')
    inside = mask>.99
    if inside.sum()<256:
        raise ValueError('too few supported pixels')
    gram = np.zeros((29,29))
    rhs = np.zeros((29,2))
    for scale in (.92,1.,1.08):
        b = exposure(donor,v*scale)
        x = design(b,v)[inside].astype(float)
        targets = np.stack([donor-b, donor-cv2.GaussianBlur(donor,(0,0),1.15)],-1)
        gram += x.T@x/len(x)
        rhs += x.T@targets[inside]/len(x)
    features = design(measured,v)
    responses = []
    for penalty in (1.5,12.):
        coeff = np.linalg.solve(gram+penalty*np.eye(29),rhs).astype('f')
        delta,detail = (features@coeff).transpose(2,0,1)
        responses.append(measured+32.*np.tanh((delta+.28*detail)/32.))
    return np.stack(responses)


def bank(frame, matrix, raw, prior, valid):
    """Use exact sensor coordinates, with no paired reference or supplied motion."""
    a = np.asarray(matrix,dtype=float)
    if (a.shape!=(2,3) or not np.isfinite(a).all() or abs(np.linalg.det(a[:,:2]))<1.e-6
            or frame.ndim!=3 or frame.shape[2]!=3 or frame.dtype!=np.uint8
            or raw.shape!=(512,512,3) or prior.shape!=raw.shape or valid.shape!=raw.shape[:2]
            or raw.dtype!=np.uint8 or prior.dtype!=np.uint8 or not np.isfinite(valid).all()):
        raise ValueError('invalid portrait')
    inverse = cv2.invertAffineTransform(a)
    size = frame.shape[1::-1]
    donor = cv2.warpAffine(gray(prior),inverse,size,flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REFLECT101)
    mask = np.zeros((512,512),'f')
    mask[122:446,84:428] = valid[122:446,84:428]
    mask = cv2.warpAffine(mask,inverse,size)
    y = gray(frame)
    # Work in a sensor subwindow to bound CPU and memory.
    rows,cols = np.where(mask>.99)
    if not len(rows):
        raise ValueError('empty sensor mask')
    box = np.s_[max(0,rows.min()-48):rows.max()+49,max(0,cols.min()-48):cols.max()+49]
    vectors = estimate(raw,valid)[:,:2] @ inverse[:,:2].T
    out = [prior]
    for v in vectors:
        for sharp in infer(y[box],donor[box],v,mask[box]):
            diff = np.zeros_like(y)
            diff[box] = sharp-y[box]
            delta = cv2.warpAffine(diff,a,(512,512))
            out.append(byte(raw.astype('f')+(delta*(valid>=.999))[...,None]))
    return np.stack(out),vectors