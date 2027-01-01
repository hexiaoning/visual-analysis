"""Blend complementary single-frame deblurring residuals without averaging the source."""
import cv2
import numpy as np


def combine(raw, predictions):
    if raw.shape != (512,512,3) or raw.dtype != np.uint8:
        raise ValueError("expected aligned 512px BGR8")
    if predictions.shape != (2,256,256,3) or not np.isfinite(predictions).all():
        raise ValueError("expected two finite half-scale BGR predictions")
    src = raw.astype('f')
    reduced = cv2.resize(src,(256,256),interpolation=cv2.INTER_AREA)
    residuals = [cv2.resize(p.astype('f')*255-reduced,(512,512),interpolation=cv2.INTER_CUBIC)
                 for p in predictions]
    def blur(x,s):
        return cv2.GaussianBlur(x,(0,0),s)
    def pixels(x):
        return np.rint(x).clip(0,255).astype('uint8')
    for d in residuals:
        yield pixels(src+d)
    # Estimate agreement on the signed change, not the mostly shared input.
    u,v = [cv2.cvtColor(d-blur(d,6.),cv2.COLOR_BGR2GRAY) for d in residuals]
    consistency = 2*blur(u*v,5.)/(blur(u*u+v*v,5.)+.5)
    gain = np.clip(consistency,0.,1.)[...,None]
    shared = .5*(residuals[0]+residuals[1])
    corrected = src + gain*shared
    yield pixels(corrected)
    # Complementary corrections keep each proposal's distinct motion edges.
    for d in residuals:
        detail = d-blur(d,2.)
        yield pixels(corrected+.55*(d-shared)+.35*detail)


def compact(raw, residual):
    """Map 128px contrast-expanded residuals back to the measured face."""
    if raw.shape != (512,512,3) or raw.dtype != np.uint8:
        raise ValueError("expected aligned 512px BGR8")
    if residual.shape != (1,128,128,3) or not np.isfinite(residual).all():
        raise ValueError("expected a single 128px BGR correction")
    src = raw.astype('f')
    change = cv2.resize(residual[0].astype('f')*127.5,(512,512),interpolation=cv2.INTER_CUBIC)
    change = 32*np.tanh(change/32)
    center = src+change
    yield np.rint(center).clip(0,255).astype('uint8')
    # Recover local contrast only where the candidate and source have common edges.
    def detail(x):
        return x-cv2.GaussianBlur(x,(0,0),2.)
    def local(z):
        return cv2.GaussianBlur(z.mean(2),(0,0),4.)
    a,b = detail(src),detail(center)
    weight = np.clip(2*local(a*b)/(local(a*a+b*b)+.5),0.,1.)
    yield np.rint(center+weight[...,None]*b).clip(0,255).astype('uint8')